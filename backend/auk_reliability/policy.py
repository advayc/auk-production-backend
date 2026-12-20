"""Explicit application policy, not a claim about the model's capabilities."""
import os, re
from .core import EditorError, EditSpec, build_plan, _quote_words
from .phrase import phrase_spans, replace_span
OPERATIONS = {
 'voice_editor': ('emotion','voice_characteristics','whisper','speed','custom','nonverbal_remove'),
 'voice_enhancer': ('enhance','denoise','dereverb'),
 'transcript_editor': ('replace','insert','delete'),
}
# Current delivery scope. Enhancer policy remains available for its separate owner.
ACTIVE_MODES = ('voice_editor', 'transcript_editor')

def selected_modes(modes=None):
 if modes is None: return ACTIVE_MODES
 if isinstance(modes,str): raise ValueError('modes must be a sequence of mode names')
 modes=tuple(modes)
 if not modes or len(set(modes))!=len(modes) or any(m not in OPERATIONS for m in modes):
  raise ValueError('Select nonempty, unique supported modes')
 return modes

# Acceptance-contract scope flag (v0.5.1). The delivery contract above stays
# voice_editor + transcript_editor until the product owner flips ACTIVE_MODES.
# The acceptance suite can already measure voice_enhancer alongside that
# contract when AUK_ACCEPTANCE_VOICE_ENHANCER is set to a true value, so the
# enhancer evidence is produced by the same gated path before the decision.
# Explicit modes always win over the flag; the flag never edits ACTIVE_MODES.
ENHANCER_ACCEPTANCE_ENV = 'AUK_ACCEPTANCE_VOICE_ENHANCER'
_FLAG_TRUE = frozenset({'1', 'true', 'yes', 'on'})

def enhancer_acceptance_opt_in(env=None):
 env = os.environ if env is None else env
 return env.get(ENHANCER_ACCEPTANCE_ENV, '').strip().lower() in _FLAG_TRUE

def acceptance_scope_modes(modes=None, env=None):
 """Modes the acceptance contract measures. Explicit modes always win.

 Default scope is the delivery contract (ACTIVE_MODES). With the enhancer
 opt-in flag set, the acceptance suite additionally measures voice_enhancer
 operations through the same gated worker path. This is measurement scope,
 not delivery scope: ACTIVE_MODES is unchanged either way.
 """
 if modes is not None: return selected_modes(modes)
 if enhancer_acceptance_opt_in(env): return tuple(ACTIVE_MODES) + ('voice_enhancer',)
 return ACTIVE_MODES

PROFILES = ('base_f32','base_q8','flash_f16')
RETRYABLE = frozenset({'inference_timeout','http_timeout','http_error','process_timeout',
 'missing_audio','invalid_base64','invalid_wav','wrong_output_duration','truncated_output',
 'silent_output','bad_pcm','qa_failed','clipped_output','quiet_output',
 'transplant_generation_mismatch'})

def plan_request(mode, operation, p, duration, limits):
 if mode not in OPERATIONS or operation not in OPERATIONS[mode]:
  raise EditorError('unsupported_operation', f'Unsupported {mode}/{operation}')
 if not isinstance(p,dict): raise EditorError('invalid_parameters','parameters must be a dictionary')
 if p.get('rights_confirmed') is not True:
  raise EditorError('rights_not_confirmed','Confirm rights to process this recording.')
 source=p.get('source_text','')
 if not isinstance(source,str) or not source.strip():
  raise EditorError('missing_transcript','Provide a human-checked source_text for content QA.')
 spec=EditSpec(operation={'voice_characteristics':'voice'}.get(operation,operation),
  source_transcript=source, seed=p.get('seed',42), emotion=p.get('emotion','calm'),
  voice_description=p.get('description',''), speed=p.get('speed_factor',1.0),
  instruction=p.get('instruction',''), expected_transcript=p.get('expected_text',''),
  sound=p.get('sound',''), target_seconds=p.get('target_seconds'))
 if mode=='transcript_editor':
  expected=p.get('edited_segment_text','')
  if not isinstance(expected,str) or not expected.strip():
   raise EditorError('empty_edited_segment','A nonempty edited_segment_text is required; include surrounding context for deletes.')
  before=p.get('segment_text','')
  if not isinstance(before,str) or not before.strip():
   raise EditorError('missing_segment_transcript','Provide checked segment_text and explicit segment_start/end_seconds.')
  old=p.get('original_text',''); text=p.get('text',''); replacement=p.get('replacement_text','')
  if operation=='replace':
   matches=phrase_spans(before,old)
   if not replacement or len(matches)!=1:
    raise EditorError('ambiguous_edit','Replacement must identify exactly one phrase inside segment_text.')
   derived=replace_span(before,matches[0],replacement)
  elif operation=='delete':
   matches=phrase_spans(before,text)
   if len(matches)!=1: raise EditorError('ambiguous_edit','Delete text must occur exactly once in segment_text.')
   derived=' '.join(replace_span(before,matches[0],'').split())
  else:
   anchor=p.get('anchor',''); position=p.get('position')
   matches=phrase_spans(before,anchor)
   if not text or len(matches)!=1 or position not in ('before','after'):
    raise EditorError('ambiguous_edit','Insertion needs a unique anchor and before/after position.')
   derived=replace_span(before,matches[0],(text+' '+anchor) if position=='before' else (anchor+' '+text))
  if ' '.join(expected.split())!=' '.join(derived.split()):
   raise EditorError('transcript_conflict','edited_segment_text does not match the requested edit.')
  span=None
  style=p.get('instruction_style','replace_prompt')
  if style=='explicit_insert' and operation!='insert':
   raise EditorError('unsupported_instruction_style','instruction_style=explicit_insert applies to insert operations only.')
  def _norm(t):
   # Unicode-safe: keep letters/digits in any script plus apostrophes, map other punctuation to space.
   return ' '.join(''.join(ch if (ch.isalnum() or ch in "'\u2019") else ' ' for ch in t.lower()).split())
  full_segment_replace=(operation=='replace' and style=='replace_prompt'
   and _norm(old) and _norm(old)==_norm(before))
  if full_segment_replace and _norm(old)==_norm(replacement):
   raise EditorError('invalid_replacement','Provide different nonempty old and new words.')
  if style=='replace_prompt':
   # v0.2.5: upstream/take-home phrasing "Replace 'old' with 'new'." (same words QA applies).
   # v0.2.6: insert and delete are expressed in the same supported form over a minimal span (confirmed on GPU
   # Oct 16: the free-form "Regenerate this speech as" prompt left the source unchanged; the Replace phrasing
   # produces the words but needs the v0.2.7 duration scaling below to fit them naturally).
   # v0.2.9 (bounded-validated 27 Oct 2026, run w2v6-20261027T150204Z): a replacement spanning the entire
   # segment no longer uses the Replace phrasing. At that scope the instruction quotes the whole old text and
   # the whole new text while the source audio speaks the old text; the Oct 20 whole-sentence test (7 cases)
   # produced old/new blended wording in 6 of 7 outputs. The vendor zero-shot TTS template ("Say the
   # following with the same voice: ..." - AuK cookbook 1.1) eliminates that text blending: 12/12 attempts
   # (4 cases x 3 seeds) decoded the exact target transcript (WER 0.0). Speaker identity at whole-sentence
   # scope still fails the strict 0.75 gate under both phrasings (12/12 below threshold, 0.567-0.728), so
   # the gate and the review_required/no-output boundary are unchanged. Span edits keep Replace.
   if operation=='replace' and full_segment_replace: span=None
   elif operation=='replace': span=(old,replacement)
   elif operation=='insert': span=(anchor,(text+' '+anchor) if position=='before' else (anchor+' '+text))
   else:
    # v0.4.0 (bounded phrasing probe 2026-11-01, run b2: 5 delete cases x 4 phrasings x 3
    # seeds, direct model-server calls): the Replace-span delete form went 0/12 on the four
    # failing cases - the model regenerates the whole utterance and its language prior
    # reinstates deleted leading words on lowercase/ambiguous onsets. The vendor zero-shot
    # TTS template with the verbatim post-delete transcript went 9/12 on the same cases, so
    # deletes no longer use the Replace form; span stays None and the verbatim branch below
    # builds the instruction. The worker's DSP boundary trim is the primary delete path;
    # this instruction is the fallback for interior deletes and trim misses.
    span=None
  # v0.2.7 (whole_clip scope only): scale the output duration by the word-count change. A fixed
  # source-length target forces added words into the same time budget (Oct 16 insert smoke on
  # p326_028: seed 42 blended 'really believed' into 'relieved', seed 44 dropped 'really', seed 43
  # fit the text but the speaker score fell to 0.735 under the 0.75 gate - all consistent with
  # rushed timing at a fixed 3.22 s). Equal-word-count edits keep the source duration exactly.
  # Localized splices keep the checked interval duration: splice() requires an exact frame match
  # and the outside PCM must stay unchanged; a longer localized insert needs a wider interval.
  before_words=len(before.split());after_words=len(expected.split())
  scaled=None
  if p.get('segment_scope')=='whole_clip' and before_words and after_words!=before_words:
   ratio=min(max(after_words/before_words,0.5),2.0)
   scaled=duration*ratio
  if style=='explicit_insert':
   # Arm-B discriminator variant (opt-in only): name the insertion point explicitly instead of
   # expressing insert as a phrase replacement. Default replace_prompt behavior is unchanged.
   pos='before' if position=='before' else 'after'
   spec=EditSpec(operation='custom',
     instruction=f"Insert {_quote_words(text)} immediately {pos} {_quote_words(anchor)}. Keep every other word, the word order, and the speaker voice unchanged.",
     source_transcript=before,expected_transcript=expected,seed=p.get('seed',42),target_seconds=scaled)
  elif operation=='delete':
   spec=EditSpec(operation='custom',
     instruction=f"Say the following with the same voice: {_quote_words(expected)}",
     source_transcript=before,expected_transcript=expected,seed=p.get('seed',42),target_seconds=scaled)
  elif span is not None:
   spec=EditSpec(operation='replace_words',old_words=span[0],new_words=span[1],
     source_transcript=before,expected_transcript=expected,seed=p.get('seed',42),target_seconds=scaled)
  elif full_segment_replace:
   spec=EditSpec(operation='custom',
    instruction=f"Say the following with the same voice: {_quote_words(replacement)}",
    source_transcript=before,expected_transcript=expected,seed=p.get('seed',42),target_seconds=scaled)
  else:
   spec=EditSpec(operation='custom',instruction=f'Regenerate this speech as: {expected}. Preserve speaker identity and naturalness.',
    source_transcript=before,expected_transcript=expected,seed=p.get('seed',42),target_seconds=scaled)
  plan=build_plan(spec,duration,limits);plan['expected_transcript']=expected
 else:
  if operation=='custom':
   contract=p.get('semantic_contract',{})
   if not isinstance(contract,dict) or contract.get('preserve_transcript') is not True:
    raise EditorError('unsupported_contract','Custom v0.2 supports only preserve_transcript=True and requires quality review.')
  plan=build_plan(spec,duration,limits)
  plan['expected_transcript']=source
 oav=p.get('output_asr_variants')
 if oav is not None:
  if (not isinstance(oav,list)
      or any(not isinstance(v,dict) or not isinstance(v.get('position'),int)
             or not isinstance(v.get('expected'),str) or not isinstance(v.get('observed'),str)
             or v.get('expected')==v.get('observed') for v in oav)):
   raise EditorError('invalid_asr_variants','output_asr_variants must be a case-scoped list of {position:int, expected:str, observed:str} entries.')
  plan['output_asr_variants']=oav
 go=p.get('generation_options')
 if go is not None:
  if (not isinstance(go,dict) or any(k not in ('num_inference_steps','guidance_scale','sway_sampling_coef') for k in go)
      or ('num_inference_steps' in go and (not isinstance(go['num_inference_steps'],int) or not 1<=go['num_inference_steps']<=128))
      or ('guidance_scale' in go and (not isinstance(go['guidance_scale'],(int,float)) or isinstance(go['guidance_scale'],bool) or not 0.0<=go['guidance_scale']<=20.0))
      or ('sway_sampling_coef' in go and (not isinstance(go['sway_sampling_coef'],(int,float)) or isinstance(go['sway_sampling_coef'],bool) or not -2.0<=go['sway_sampling_coef']<=2.0))):
   raise EditorError('invalid_generation_options','generation_options must be a case-scoped dict with num_inference_steps (int 1-128), guidance_scale (number 0-20) and/or sway_sampling_coef (number -2..2).')
  plan['generation_options']=go
 plan['mode']=mode;plan['public_operation']=operation
 plan['identity_required']=operation!='voice_characteristics'
 plan['quality_review_required']=True
 return plan
