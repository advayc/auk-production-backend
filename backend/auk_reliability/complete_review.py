"""Default-off complete short utterance review with a nested saved-donor edit.

This derives two distinct authorities: reviewed complete utterance and exact
five-word nested editable support. No caller-selected nested sample bounds.
No ASR alias, corrected-source exception, generation, or listening assertion.
"""
import math
from .core import EditorError, normalized_tokens
from .transplant import SAMPLE_RATE

MAX_WORDS = 12
FULL_SENTENCE_MAX_WORDS = 14
MAX_SECONDS = 5.0


def _fail(message):
    raise EditorError('complete_review_invalid',message)


def _hits(words, target):
    return [i for i in range(len(words)-len(target)+1) if words[i:i+len(target)]==target]


def _sample(value):
    try:
        if isinstance(value,bool) or not isinstance(value,(int,float,str)):
            raise ValueError()
        value=float(value)
        if not math.isfinite(value) or not 0<=value<=MAX_SECONDS:
            raise ValueError()
        return round(value*SAMPLE_RATE)
    except (TypeError,ValueError,OverflowError):
        _fail('Complete review needs valid finite measured timing within five seconds.')


def derive_nested_review(parameters, nested_context, *, full_sentence_context=False):
    """Validate both textual contexts and derive nested support from signed words."""
    p=parameters
    if (not isinstance(nested_context,dict) or set(nested_context)!= {'before','after'}
            or any(not isinstance(nested_context[k],str) for k in ('before','after'))
            or p.get('alignment_source')!='asr_accepted' or p.get('span_confirmed') is not True
            or p.get('segment_scope')=='whole_clip'):
        _fail('Explicit complete ASR-accepted review and before/after nested text required.')
    full,review,edited=map(normalized_tokens,(p.get('source_text',''),p.get('segment_text',''),p.get('edited_segment_text','')))
    before,after=map(normalized_tokens,(nested_context['before'],nested_context['after']))
    limit=FULL_SENTENCE_MAX_WORDS if full_sentence_context else MAX_WORDS
    if len(full)<6 or len(full)>limit or review!=full or len(edited)!=len(full):
        _fail(f'Explicitly reviewed complete short utterance of six to {limit} words required.')
    if len(before)!=5 or len(after)!=5 or [i for i,(a,b) in enumerate(zip(before,after)) if a!=b]!=[2]:
        _fail('Exactly one central replacement with two unchanged context words per side required.')
    if full_sentence_context and (min(len(before[2]),len(after[2]))>3 or after[2] in full):
        _fail('Full-sentence context requires one short replacement absent from the original reference.')
    hits=_hits(full,before);edit_hits=_hits(edited,after)
    if len(hits)!=1 or edit_hits!=hits:
        _fail('Nested source and edited contexts must each be unique at the same occurrence.')
    i=hits[0]
    if edited!=full[:i]+after+full[i+5:]:
        _fail('Complete edited transcript changes words outside the nested one-token edit.')
    measured=p.get('reviewed_span_words') or {}
    if not isinstance(measured,dict):_fail('Malformed complete review timing evidence.')
    words=measured.get('words')
    if (type(measured.get('source_token_start')) is not int or measured['source_token_start']!=0
            or not isinstance(words,list) or len(words)!=len(full)
            or any(not isinstance(w,dict) or normalized_tokens(w.get('word',''))!=[token] for token,w in zip(full,words))):
        _fail('Complete review must bind all genuinely measured source words.')
    sl,sh=_sample(p.get('segment_start_seconds')),_sample(p.get('segment_end_seconds'))
    boundaries=[(_sample(w.get('start')),_sample(w.get('end'))) for w in words]
    if (not 0<=sl<sh<=round(MAX_SECONDS*SAMPLE_RATE) or any(not sl<=a<b<=sh for a,b in boundaries)
            or any(a[1]>b[0] for a,b in zip(boundaries,boundaries[1:]))):
        _fail('Complete reviewed word timings overlap or extend outside reviewed support.')
    changed=p.get('changed_span_words')
    if (not isinstance(changed,list) or len(changed)!=1 or not isinstance(changed[0],dict)
            or normalized_tokens(changed[0].get('word',''))!=[before[2]]
            or (_sample(changed[0].get('start')),_sample(changed[0].get('end')))!=boundaries[i+2]):
        _fail('Nested changed word does not equal the authenticated change timing.')
    return {'before':nested_context['before'],'after':nested_context['after'],
            'source_token_start':i,'nested_samples':[boundaries[i][0],boundaries[i+4][1]],
            'reviewed_samples':[sl,sh]}


def nested_parameters(parameters, evidence, *, full_sentence_context=False):
    """Project authenticated complete context onto bounded nested edit; internal only.

    Call only after verifying both HMACs, exact complete crop ASR, immutable mix
    proof. The saved donor path separately requires fresh complete raw ASR and
    exact measured nested source timings. Reject any descriptor disagreement.
    """
    if not isinstance(evidence,dict) or evidence!=derive_nested_review(parameters,
                    {'before':evidence.get('before'),'after':evidence.get('after')},full_sentence_context=full_sentence_context):
        _fail('Nested review descriptor disagrees with authenticated complete review.')
    p=parameters;i=evidence['source_token_start'];original=p['reviewed_span_words'];words=original['words']
    selected=words[i:i+5];prior=words[i-1]['end'] if i else original['previous_word_end']
    following=words[i+5]['start'] if i+5<len(words) else original['next_word_start']
    return {**p,'segment_text':evidence['before'],'edited_segment_text':evidence['after'],
            'original_text':evidence['before'],'replacement_text':evidence['after'],
            'segment_start_seconds':selected[0]['start'],'segment_end_seconds':selected[-1]['end'],
            'reviewed_span_words':{'source_token_start':i,'words':[dict(w) for w in selected],
                                    'previous_word_end':prior,'next_word_start':following}}
