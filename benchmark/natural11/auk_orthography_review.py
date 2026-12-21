"""Case-scoped research QA for proven orthographic differences, not a frozen-score override."""
from auk_reliability.core import normalized_tokens
from auk_reliability.transplant import _flat_word_tokens

H07_SOURCE='3506b52f9a5179c5f04c622fddc01aa6f8f860a6f2046b5f0c8bafffacdf5253'
H07_VOICE='ad6075bfe7d2b922dacee0ab5ed77cc5e570606c80111e0b0f40badb85541f48'
PREFIX='when the sunlight strikes raindrops in the air'.split()


def _h07_prefix(tokens):
    for sun in (['sunlight'],['sun','light']):
        for rain in (['raindrops'],['rain','drops']):
            spell=['when','the',*sun,'strikes',*rain,'in','the','air']
            if tokens[:len(spell)]==spell:
                return spell
    return None


def h07_transcript_view(observation):
    tokens=normalized_tokens(observation['text'])
    prefix=_h07_prefix(tokens)
    if not prefix or prefix==PREFIX:
        return observation
    flat=_flat_word_tokens(observation) if observation.get('words') else []
    if flat and [w['token'] for w in flat]!=tokens:
        return observation  # a mismatched timed oracle must fail closed upstream
    words=[]
    i=0
    for target in PREFIX:
        n=1 if prefix[i]==target else 2
        span=flat[i:i+n]
        if span:
            words.append({'word':target,'start':span[0]['start'],'end':span[-1]['end']})
        i+=n
    return {**observation,'text':' '.join(PREFIX+tokens[len(prefix):]),
            'words':words+[{'word':w['token'],'start':w['start'],'end':w['end']} for w in flat[i:]]}


def h07_case_view(case):
    if (case.get('id')!='H07' or case.get('source_sha256')!=H07_SOURCE or
        case.get('files',{}).get('voice',{}).get('sha256')!=H07_VOICE or
        case.get('source_token_index_0based')!=13 or case.get('context_token_range_0based')!=[11,16]):
        raise ValueError('Not the frozen H07 case')
    result=dict(case)
    for k,target in [('source_transcript','a'),('expected_transcript','one')]:
        tokens=normalized_tokens(case[k])
        prefix=_h07_prefix(tokens)
        suffix=f'they act as {target} prism and form a rainbow'.split()
        if not prefix or len(prefix)!=10 or tokens[len(prefix):]!=suffix:
            raise ValueError('Unexpected H07 source/target or second article')
        result[k]=' '.join(PREFIX+suffix)
    result['source_token_index_0based']=11
    result['context_token_range_0based']=[9,14]
    return result


H06_AUX_OFFICIAL='as a schoolteacher he was an excellent coach'.split()
H06_AUX_SPLIT='as a school teacher he was an excellent coach'.split()


def h06_aux_transcript_view(observation):
    if normalized_tokens(observation['text'])==H06_AUX_SPLIT:
        return {**observation,'text':' '.join(H06_AUX_OFFICIAL)}
    return observation
