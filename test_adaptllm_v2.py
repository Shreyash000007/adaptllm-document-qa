"""Offline tests: no real model download, no fabricated model-quality results."""
from pathlib import Path
import json
import tempfile
import unittest

from adaptllm_core import (FIELDS, HybridRetriever, answer, balanced_subset, dumps,
    equivalent, make_cases, make_question, parse_output, parse_query, parse_record,
    prepare, result, score_output, split_documents, retrieval_metrics)
from adaptllm_training import encode_answer_only, verify_answer_masks, AnswerOnlyCollator


def record(i=1, **overrides):
    row = dict(DocumentNo=f'DEMO-A-DOC-{i:04d}', Title=f'Annual Drawing {i}', ProjectID='DEMO',
        ResponsiblePerson='Demo Person', PrintSize='A4', CompletionPercentage='50', Version='1',
        Discipline='Mechanical', PackageNo='PK01', UnitNo='001', ReviewCode='APPROVED',
        AsBuiltRequired='False', Confidential='True', ReviewStatus='Issued For Review')
    row.update(overrides)
    return row


class FakeTokenizer:
    """Byte tokenizer for testing masks; never used to train the real model."""
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [b+10 for b in text.encode('utf-8')]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i-10 for i in ids if i>=10).decode('utf-8')

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        assert not enable_thinking
        text='\n'.join(m['role']+':'+m['content'] for m in messages)+'\nassistant:'
        return self.encode(text)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.records={r['DocumentNo']:r for r in [record(1),record(2,Title='Budget Review')]}
        self.retriever=HybridRetriever(self.records)

    def test_parser_handles_indentation_and_commas(self):
        r=parse_record('  DocumentNo: DEMO-A-DOC-0001, Title: Drawing, Unit 5, PrintSize: A4  ')
        self.assertEqual(r['Title'],'Drawing, Unit 5')
        self.assertEqual(r['PrintSize'],'A4')

    def test_duplicate_source_field_rejected(self):
        with self.assertRaises(ValueError):
            parse_record('DocumentNo: DEMO-A-DOC-0001, Title: A, Title: B')

    def test_natural_owner_question(self):
        q='Who is responsible for document DEMO-A-DOC-0001?'
        self.assertEqual(self.retriever.lookup(q),answer(record(1),'ResponsiblePerson'))

    def test_natural_boolean_question(self):
        self.assertEqual(self.retriever.lookup('Is document DEMO-A-DOC-0001 confidential?')['value'],'Yes')

    def test_all_generated_templates_parse_to_correct_field(self):
        for field in FIELDS:
            for v in range(4):
                for use_title in [False,True]:
                    q=make_question(record(1),field,v,use_title)
                    self.assertEqual(parse_query(q).field,field,q)

    def test_exact_id_not_substring(self):
        self.assertEqual(self.retriever.lookup('What is the print size for document DEMO-A-DOC-00010?')['status'],'NOT_FOUND')

    def test_title_normalization(self):
        r=self.retriever.lookup('What is the print size for document “ANNUAL-Drawing 1”?')
        self.assertEqual(r['value'],'A4')

    def test_title_words_do_not_create_extra_intents(self):
        rows=[record(1,Title='As-Built Diagram - Latest Version')]
        h=HybridRetriever({r['DocumentNo']:r for r in rows})
        q='I need the discipline for document "As-Built Diagram - Latest Version".'
        self.assertEqual(h.lookup(q)['value'],'Mechanical')

    def test_identifier_inside_quoted_title_is_not_an_id_query(self):
        r=record(1,Title='Drawing DEMO-B-DOC-9999')
        h=HybridRetriever({r['DocumentNo']:r})
        self.assertEqual(h.lookup('What is the print size for document "Drawing DEMO-B-DOC-9999"?')['value'],'A4')

    def test_duplicate_title_requires_clarification(self):
        rows=[record(1,Title='Budget Summary'),record(2,Title='Budget-Summary')]
        r=HybridRetriever({x['DocumentNo']:x for x in rows})
        self.assertEqual(r.lookup('What is the print size for document "Budget Summary"?')['status'],'CLARIFY')

    def test_partial_title_returns_candidates_not_value(self):
        found=self.retriever.retrieve('What is the print size for document "Annual Drawing"?')
        self.assertIn('DEMO-A-DOC-0001',found['ids'])
        self.assertEqual(found['status'],'CLARIFY')
        self.assertIsNone(self.retriever.lookup('What is the print size for document "Annual Drawing"?')['value'])

    def test_missing_field_and_zero(self):
        self.assertEqual(answer(record(1,CompletionPercentage='0'),'CompletionPercentage')['value'],'0')
        r=record();r.pop('PrintSize')
        self.assertEqual(answer(r,'PrintSize')['status'],'NOT_FOUND')

    def test_multifield_and_aggregate_unsupported(self):
        for q in ['What is the print size and discipline for document DEMO-A-DOC-0001?',
                  'How many documents have print size A4?',
                  'What is the print size for document DEMO-A-DOC-0001 and why?']:
            self.assertEqual(parse_query(q).kind,'unsupported')

    def test_scoring_preserves_meaningful_punctuation(self):
        self.assertFalse(equivalent('1.2','1-2','Version'))
        self.assertFalse(equivalent('A-4','A4','PrintSize'))
        self.assertFalse(equivalent('001','1','UnitNo'))
        self.assertTrue(equivalent('50.0%','50','CompletionPercentage'))

    def test_schema_rejects_prose_extra_keys_and_wrong_types(self):
        good=result('ANSWER','PrintSize','DEMO-A-DOC-0001','A4')
        for bad in ['Answer: '+dumps(good),dumps(dict(good,extra=1)),dumps(dict(good,value=4)),
                    dumps(result('NOT_FOUND')),dumps(result('UNSUPPORTED','PrintSize'))]:
            self.assertIsNone(parse_output(bad))

    def test_correct_value_wrong_document_is_not_correct(self):
        case=dict(expected=answer(record(1),'PrintSize'))
        scored=score_output(dumps(answer(record(2),'PrintSize')),case,[record(2)])
        self.assertFalse(scored['task_correct'])

    def test_correct_value_without_evidence_is_unsupported(self):
        case=dict(expected=answer(record(1),'PrintSize'))
        scored=score_output(dumps(case['expected']),case,[record(2)])
        self.assertTrue(scored['task_correct'])
        self.assertFalse(scored['correct_and_supported'])
        self.assertTrue(scored['unsupported_answer'])

    def test_counterfactual_value_is_scored_against_supplied_context(self):
        changed=record(1,PrintSize='A0')
        case=dict(expected=answer(changed,'PrintSize'))
        self.assertFalse(score_output(dumps(answer(record(1),'PrintSize')),case,[changed])['task_correct'])
        self.assertTrue(score_output(dumps(case['expected']),case,[changed])['correct_and_supported'])

    def test_splits_disjoint_reproducible(self):
        records={r['DocumentNo']:r for r in [record(i) for i in range(100)]}
        s=split_documents(records)
        self.assertEqual(s,split_documents(dict(reversed(list(records.items())))))
        self.assertEqual([len(x) for x in s.values()],[70,15,15])
        self.assertFalse(set(s['train']) & set(s['test']))

    def test_training_contexts_never_use_validation_or_test_documents(self):
        records={r['DocumentNo']:r for r in [record(i) for i in range(100)]}
        s=split_documents(records)
        cases=make_cases(s['train'],records,'train')
        heldout=set(s['validation']+s['test'])
        self.assertFalse({r['DocumentNo'] for c in cases for r in c['contexts']} & heldout)

    def test_reference_labels_score_correctly_without_retriever(self):
        records={r['DocumentNo']:r for r in [record(i) for i in range(20)]}
        for c in make_cases(list(records),records,'test'):
            s=score_output(dumps(c['expected']),c,c['contexts'])
            self.assertTrue(s['task_correct'],c['id'])
            self.assertTrue(s['correct_and_supported'],c['id'])

    def test_bm25_ranks_distinctive_title(self):
        self.assertEqual(self.retriever.bm25('Budget Review')[0],'DEMO-A-DOC-0002')

    def test_fuzzy_recall_is_distinct_from_answering(self):
        rows=[record(i) for i in range(20)]
        records={r['DocumentNo']:r for r in rows}
        report=retrieval_metrics(make_cases(list(records),records,'validation'),HybridRetriever(records))
        self.assertEqual(report['partial_title']['expected_action'],'CLARIFY')
        self.assertEqual(report['partial_title']['clarification_action_pct'],100)
        self.assertIn('routed_hybrid_recall_at_3_pct',report['typo_title'])

    def test_balanced_smoke_covers_every_category(self):
        records={r['DocumentNo']:r for r in [record(i) for i in range(30)]}
        cases=make_cases(list(records),records,'test')
        chosen=balanced_subset(cases,24)
        self.assertEqual({c['category'] for c in cases},{c['category'] for c in chosen})

    def test_prepare_rejects_different_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.txt'
            path.write_text('\n'.join(', '.join(f'{k}: {v}' for k,v in record(i).items()) for i in range(20)),encoding='utf-8')
            prepare(path,Path(tmp)/'out')
            with self.assertRaises(ValueError):
                prepare(path,Path(tmp)/'out',seed=12)


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer=FakeTokenizer()
        self.case=dict(id='unit',question='Is document DEMO-A-DOC-0001 confidential?',
                       contexts=[record(1)],expected=answer(record(1),'Confidential'))

    def test_only_answer_and_eos_supervised(self):
        audited=verify_answer_masks(self.tokenizer,[self.case],10000)
        self.assertGreater(audited[0]['ignored_prompt_tokens'],audited[0]['supervised_tokens'])
        self.assertEqual(json.loads(audited[0]['supervised_text']),self.case['expected'])

    def test_overlength_fails_instead_of_truncating(self):
        with self.assertRaises(ValueError):
            encode_answer_only(self.tokenizer,self.case,16)

    def test_collator_masks_padding_and_preserves_eos(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch not installed')
        rows=[encode_answer_only(self.tokenizer,self.case,10000)]
        shorter=dict(self.case,contexts=[])
        rows.append(encode_answer_only(self.tokenizer,shorter,10000))
        batch=AnswerOnlyCollator(self.tokenizer.pad_token_id)(rows)
        self.assertTrue((batch['labels'][batch['attention_mask']==0]==-100).all())
        self.assertEqual(batch['labels'][0,len(rows[0]['labels'])-1].item(),self.tokenizer.eos_token_id)


if __name__=='__main__':
    unittest.main(verbosity=2)
