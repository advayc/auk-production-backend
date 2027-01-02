"""Opt-in server-owned proof and byte-bound MP3 QA for reviewed localized replace.

Known aligned stems only. This is not source separation or a listening approval.
"""
from pathlib import Path
import json, math, re, shutil, subprocess, tempfile, time, uuid, wave
from .core import (EditorError, atomic_json, sha256_file, flow_mac,
                   flow_evidence_verify, normalized_tokens, FLOW_SESSION_ID)
from .remix import check_bed_format
from .transplant import _read_mono, _write_mono, SAMPLE_RATE
from .complete_review import derive_nested_review

TTL_SECONDS = 900
FULL_SENTENCE_REFERENCE_MODE = 'complete_original_dry_full_sentence_context'


def _fail(code, message):
    raise EditorError(code, message)


def _state_path(root, session_id):
    if not isinstance(session_id, str) or not FLOW_SESSION_ID.fullmatch(session_id):
        _fail('delivery_review_invalid', 'Invalid worker-owned review session.')
    return Path(root) / (session_id + '.delivery.json')


def _recovery_path(root,session_id):
    return _state_path(root,session_id).with_name(session_id+'.duration-recovery.json')


def _marker_matches(path,proof_id):
    try:
        return json.loads(path.read_text())=={'proof_id':proof_id}
    except (OSError,ValueError):
        return False


def revoke_review(root, session_id):
    if root is not None:
        _state_path(root, session_id).unlink(missing_ok=True)
        # Revokes unused duration-recovery offers even after correction and
        # reverting to identical text. The worker prunes their snapshots.
        _recovery_path(root,session_id).unlink(missing_ok=True)


def _valid_confirmation(conf):
    return (isinstance(conf,dict) and set(conf)=={'confirmed_monotonic','slice_sha256'}
        and type(conf['confirmed_monotonic']) in (float,int)
        and math.isfinite(conf['confirmed_monotonic'])
        and 0<=conf['confirmed_monotonic']<=time.monotonic()
        and isinstance(conf['slice_sha256'],str)
        and re.fullmatch(r'[0-9a-f]{64}',conf['slice_sha256']) is not None)


def delivery_payload(parameters, evidence):
    return {'span_mac': parameters.get('flow_mac'),
            'session_id': (parameters.get('flow_evidence') or {}).get('session_id'),
            'edited_segment_text': parameters.get('edited_segment_text'),
            'original_text': parameters.get('original_text'),
            'replacement_text': parameters.get('replacement_text'),
            'review': evidence}


def bind_review(root, session_id, key, parameters, proof_id, source_sha, *, saved_donor_proof=None, retime_neighbors=False, complete_review_context=None, local_literal_proof=None, confirmation_evidence=None, resynthesize_context=False):
    if not isinstance(proof_id, str) or not re.fullmatch(r'[0-9a-f]{32}', proof_id):
        _fail('delivery_proof_invalid', 'Use the proof ID issued by the worker.')
    evidence = {'proof_id':proof_id, 'source_sha256':source_sha, 'nonce':uuid.uuid4().hex,
                'operation':'replace', 'retime_neighbors':retime_neighbors}
    full_sentence=(isinstance(local_literal_proof,dict) and local_literal_proof.get('reference_mode')==FULL_SENTENCE_REFERENCE_MODE)
    if (type(resynthesize_context) is not bool or resynthesize_context!=full_sentence or
        (full_sentence and (retime_neighbors is not True or not _valid_confirmation(confirmation_evidence)))):
        _fail('delivery_review_invalid','Full-sentence context requires explicit authenticated resynthesis and retiming consent.')
    if full_sentence:evidence['resynthesize_context']=True
    if type(retime_neighbors) is not bool or (retime_neighbors and saved_donor_proof is None and local_literal_proof is None):
        _fail('delivery_review_invalid','Explicit retiming consent requires an authenticated donor review.')
    if confirmation_evidence is not None:
        if not _valid_confirmation(confirmation_evidence):
            _fail('delivery_review_invalid','Invalid host confirmation evidence.')
        evidence['confirmation']=dict(confirmation_evidence)
    if saved_donor_proof is not None:
        if (not isinstance(saved_donor_proof,dict) or set(saved_donor_proof)!= {'donor_id','donor_sha256'}
            or not re.fullmatch(r'[0-9a-f]{32}',str(saved_donor_proof['donor_id']))
            or not re.fullmatch(r'[0-9a-f]{64}',str(saved_donor_proof['donor_sha256']))):
            _fail('delivery_review_invalid','Invalid server-issued saved-donor proof.')
        evidence['saved_donor']=dict(saved_donor_proof)
    if local_literal_proof is not None:
        if (saved_donor_proof is not None or complete_review_context is None or retime_neighbors is not True or not isinstance(local_literal_proof,dict)
            or set(local_literal_proof)!={'token_id','adapter_sha256','reference_mode'}
            or not re.fullmatch(r'[0-9a-f]{32}',str(local_literal_proof['token_id']))
            or not re.fullmatch(r'[0-9a-f]{64}',str(local_literal_proof['adapter_sha256']))
            or local_literal_proof['reference_mode'] not in ('complete_original_dry',FULL_SENTENCE_REFERENCE_MODE)):
            _fail('delivery_review_invalid','Invalid or ambiguous local literal proof; complete review required.')
        evidence['local_literal']=dict(local_literal_proof)
    if complete_review_context is not None:
        if saved_donor_proof is None and local_literal_proof is None:_fail('complete_review_invalid','Complete review requires a donor proof.')
        evidence['complete_review']=derive_nested_review(parameters,complete_review_context,full_sentence_context=full_sentence)
    mac = flow_mac(key, delivery_payload(parameters, evidence))
    atomic_json(_state_path(root, session_id), {'review':evidence, 'mac':mac, 'issued':time.time()})
    return evidence,mac


def _recovery_binding(parameters):
    """The exact failed session/edit, excluding the consumed delivery nonce."""
    payload=delivery_payload(parameters,None)
    del payload['review']
    return payload


def verify_exact_sum(dry, bed, mixed):
    check_bed_format(dry, bed)
    check_bed_format(dry, mixed)
    d,b,m = map(_read_mono, (dry,bed,mixed))
    for path, samples in ((dry,d),(bed,b),(mixed,m)):
        with wave.open(str(path)) as w:
            if w.getnframes()!=len(samples) or w.getcomptype()!='NONE':
                _fail('delivery_mix_proof_failed','Original stem PCM is truncated or compressed.')
    if not d or len(d)!=len(b) or len(d)!=len(m) or any(x+y!=z for x,y,z in zip(d,b,m)):
        _fail('delivery_mix_proof_failed', 'Original mixed PCM must equal supplied dry voice plus original bed at every sample, without clipping.')
    return len(d)


class MixProofRegistry:
    """In-memory one-use worker registry, with private hash-bound stem snapshots."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.pending = {}

    def register(self, dry, bed, original_mix):
        proof_id = uuid.uuid4().hex
        directory = self.root / proof_id
        directory.mkdir(mode=0o700)
        try:
            paths, hashes = {}, {}
            for k,source in (('dry',dry),('bed',bed),('original_mix',original_mix)):
                source = Path(source).resolve()
                target = directory / (k+'.wav')
                h = sha256_file(source)
                shutil.copyfile(source,target)
                if sha256_file(target)!=h or sha256_file(source)!=h:
                    _fail('delivery_proof_stale','Stem changed during registration.')
                paths[k]=target
                hashes[k]=h
            frames=verify_exact_sum(paths['dry'],paths['bed'],paths['original_mix'])
            data={'paths':paths,'hashes':hashes,'frames':frames,'issued':time.monotonic()}
            self.pending[proof_id]=data
            return proof_id
        except Exception:
            shutil.rmtree(directory,ignore_errors=True)
            raise

    def register_donor(self,proof_id,donor):
        proof=self.pending.get(proof_id)
        if proof is None or time.monotonic()-proof['issued']>TTL_SECONDS or 'donor' in proof or 'local_literal' in proof:
            _fail('delivery_proof_stale','Saved donor must bind one fresh, unused mix proof.')
        source=Path(donor).resolve()
        target=proof['paths']['dry'].parent/'saved-donor.wav'
        h=sha256_file(source)
        try:
            shutil.copyfile(source,target)
            check_bed_format(target,target)
            pcm=_read_mono(target)
            with wave.open(str(target)) as w:
                if not pcm or len(pcm)!=w.getnframes():_fail('delivery_proof_invalid','Saved donor PCM missing or truncated.')
            if sha256_file(target)!=h or sha256_file(source)!=h:
                _fail('delivery_proof_stale','Saved donor changed during registration.')
            descriptor={'donor_id':uuid.uuid4().hex,'donor_sha256':h}
            proof['donor']={'descriptor':descriptor,'path':target}
            return dict(descriptor)
        except Exception:
            target.unlink(missing_ok=True)
            raise

    def register_duration_recovery(self, original, donor, parameters, request_id, donor_sha, timing, flow_registry):
        """Host-only: snapshot one donor from an already-consumed ordinary request.

        The new proof cannot be claimed until the original session issues a fresh
        MAC-bound review, explicitly consenting to neighbor retime. Never renew the
        old proof or accept a candidate path from a request parameter.
        """
        self.recheck(original)
        binding=_recovery_binding(parameters)
        confirmation=parameters['delivery_review'].get('confirmation')
        if not _valid_confirmation(confirmation):
            _fail('delivery_review_invalid','Recovery requires an original authenticated reviewed-slice confirmation.')
        # One outstanding offer per session. Expired or revoked offers are
        # removed from pending state and only their unused private snapshots.
        self.prune_duration_recoveries()
        for pid,item in list(self.pending.items()):
            prior=item.get('duration_recovery')
            if prior and prior['binding']['session_id']==binding['session_id']:
                self._discard_duration_recovery(pid)
        if sha256_file(donor)!=donor_sha:
            _fail('delivery_proof_stale','Original generation changed after inspection.')
        proof_id=self.register(original['paths']['dry'],original['paths']['bed'],original['paths']['original_mix'])
        try:
            proof=self.pending[proof_id]
            if proof['hashes']!=original['hashes'] or proof['frames']!=original['frames']:
                _fail('delivery_proof_stale','Recovered source differs from original mix proof.')
            descriptor=self.register_donor(proof_id,donor)
            if descriptor['donor_sha256']!=donor_sha:
                _fail('delivery_proof_stale','Recovered donor differs from inspected generation.')
            marker=_recovery_path(flow_registry,binding['session_id'])
            proof['duration_recovery']={'binding':binding,'failed_request_id':request_id,
                'original_slice_sha256':confirmation['slice_sha256'],'marker':marker,
                'timing':{k:list(timing[k]) for k in ('source_word_samples','donor_word_samples','authorized_samples')}}
            atomic_json(marker,{'proof_id':proof_id})
            proof['duration_recovery']['offered_monotonic']=time.monotonic()
            return proof_id,descriptor
        except Exception:
            if 'duration_recovery' in self.pending.get(proof_id,{}):
                self._discard_duration_recovery(proof_id)
            else:
                self.pending.pop(proof_id,None)
                shutil.rmtree(self.root/proof_id,ignore_errors=True)
            raise

    def _discard_duration_recovery(self,proof_id):
        proof=self.pending.get(proof_id)
        if not proof or 'duration_recovery' not in proof:
            return
        # Only IDs minted by register(), only unconsumed recovery snapshots.
        # Never delete the consumed original proof or a claimed delivery asset.
        if not isinstance(proof_id,str) or not re.fullmatch(r'[0-9a-f]{32}',proof_id):
            _fail('delivery_proof_invalid','Invalid registry-owned recovery proof id.')
        recovery=proof['duration_recovery']
        if _marker_matches(recovery['marker'],proof_id):
            recovery['marker'].unlink(missing_ok=True)
        directory=self.root/proof_id
        try:
            if directory.is_symlink():directory.unlink(missing_ok=True)
            else:shutil.rmtree(directory)
        except FileNotFoundError:pass
        except OSError:
            # The marker is revoked; retain pending state for subsequent
            # cleanup instead of orphaning an unused private directory.
            return
        del self.pending[proof_id]

    def prune_duration_recoveries(self,*,all_unused=False):
        for pid,item in list(self.pending.items()):
            recovery=item.get('duration_recovery')
            if recovery and (all_unused or time.monotonic()-item['issued']>TTL_SECONDS
                    or not _marker_matches(recovery['marker'],pid)):
                self._discard_duration_recovery(pid)

    def register_local_literal(self,proof_id,adapter_sha256,*,full_sentence_context=False):
        proof=self.pending.get(proof_id)
        if proof is None or time.monotonic()-proof['issued']>TTL_SECONDS or 'donor' in proof or 'local_literal' in proof:
            _fail('delivery_proof_stale','Local literal must bind one fresh unused known mix proof.')
        if not re.fullmatch(r'[0-9a-f]{64}',str(adapter_sha256)):
            _fail('delivery_proof_invalid','Invalid host local adapter identity.')
        descriptor={'token_id':uuid.uuid4().hex,'adapter_sha256':adapter_sha256,'reference_mode':FULL_SENTENCE_REFERENCE_MODE if full_sentence_context else 'complete_original_dry'}
        proof['local_literal']=descriptor
        return dict(descriptor)

    def claim(self, parameters, source_sha, flow_registry, *, allow_saved_donor=False, allow_complete_review=False, allow_local_literal=False, allow_duration_recovery=False, allow_full_sentence_context=False):
        p=parameters
        review=p.get('delivery_review')
        sid=(p.get('flow_evidence') or {}).get('session_id')
        mac=p.get('delivery_mac')
        local=review.get('local_literal') if isinstance(review,dict) else None
        full_sentence=isinstance(local,dict) and local.get('reference_mode')==FULL_SENTENCE_REFERENCE_MODE
        if (not isinstance(review,dict) or review.get('operation')!='replace'
            or type(review.get('retime_neighbors')) is not bool
            or (review.get('retime_neighbors') and 'saved_donor' not in review and 'local_literal' not in review)
            or ('saved_donor' in review and not allow_saved_donor)
            or ('complete_review' in review and (not allow_complete_review or not ('saved_donor' in review or 'local_literal' in review)))
            or ('local_literal' in review and (not allow_local_literal or 'complete_review' not in review or 'saved_donor' in review or review.get('retime_neighbors') is not True))
            or (full_sentence and (not allow_full_sentence_context or review.get('resynthesize_context') is not True
                or not _valid_confirmation(review.get('confirmation'))))
            or (not full_sentence and 'resynthesize_context' in review)
            or review.get('source_sha256')!=source_sha or p.get('span_confirmed') is not True
            or p.get('alignment_source') not in ('user_corrected','asr_accepted')
            or p.get('background_bed_path') or p.get('output_asr_variants') or p.get('segment_asr_variants')):
            _fail('delivery_review_invalid','Verified delivery needs bound reviewed one-word replacement and worker-owned stems; unsupported evidence rejected.')
        state_path=_state_path(flow_registry,sid)
        if not flow_evidence_verify(flow_registry,sid,delivery_payload(p,review),mac):
            _fail('delivery_review_invalid','Verified delivery review MAC mismatch.')
        try:
            state=json.loads(state_path.read_text())
        except (OSError, ValueError):
            _fail('delivery_review_stale','Verified delivery review is stale or already used.')
        if (state.get('review')!=review or state.get('mac')!=mac
            or not 0<=time.time()-state.get('issued',0)<=TTL_SECONDS):
            _fail('delivery_review_stale','Verified delivery review is stale or superseded.')
        before,after=map(normalized_tokens,(p['segment_text'],p['edited_segment_text']))
        diffs=[i for i,(x,y) in enumerate(zip(before,after)) if x!=y]
        if len(before)!=len(after) or len(diffs)!=1:
            _fail('delivery_review_invalid','Only a single reviewed localized replacement is qualified.')
        measured=p.get('changed_span_words')
        if not isinstance(measured,list) or len(measured)!=1 or normalized_tokens(measured[0].get('word',''))!=[before[diffs[0]]]:
            _fail('delivery_review_invalid','Established changed-word timing required; no neighbor retiming authorized.')
        self.prune_duration_recoveries()
        proof=self.pending.get(review.get('proof_id'))
        if proof is None or time.monotonic()-proof['issued']>TTL_SECONDS or proof['hashes']['dry']!=source_sha:
            _fail('delivery_proof_stale','Known aligned source/bed proof is missing, expired, or for another source.')
        recovery=proof.get('duration_recovery')
        if recovery:
            confirmation=review.get('confirmation')
            if (not allow_duration_recovery or review.get('retime_neighbors') is not True
                    or 'saved_donor' not in review or 'complete_review' in review or 'local_literal' in review
                    or _recovery_binding(p)!=recovery['binding']):
                _fail('delivery_review_invalid','Duration recovery requires a new explicit retime review for the same failed edit and session.')
            # This evidence is created by TranscriptSession from the actual
            # consumed confirmation token, then authenticated in delivery_mac.
            # A separately confirmed token from before the failure cannot be
            # used directly through span_params() to bypass fresh review.
            if (not _valid_confirmation(confirmation)
                    or confirmation['confirmed_monotonic']<=recovery['offered_monotonic']
                    or confirmation['slice_sha256']!=recovery['original_slice_sha256']):
                _fail('delivery_review_invalid','Duration recovery requires post-offer confirmation of the exact original reviewed audio slice.')
        if 'complete_review' in review:
            nested=review['complete_review']
            if (not isinstance(nested,dict) or nested!=derive_nested_review(p,{'before':nested.get('before'),'after':nested.get('after')},full_sentence_context=full_sentence)):
                _fail('complete_review_invalid','Signed nested descriptor differs from complete review.')
        if 'local_literal' in review:
            if proof.get('local_literal')!=review['local_literal'] or 'donor' in proof:
                _fail('delivery_proof_stale','Local literal descriptor differs from registered known mix proof.')
        elif 'local_literal' in proof:
            _fail('delivery_review_invalid','Registered local literal requires authenticated opt-in; no fallback.')
        if 'saved_donor' in review:
            donor=proof.get('donor') or {}
            if donor.get('descriptor')!=review['saved_donor']:
                _fail('delivery_proof_stale','Saved donor does not match registered mix proof.')
            try: unchanged=sha256_file(donor['path'])==donor['descriptor']['donor_sha256']
            except OSError: unchanged=False
            if not unchanged:_fail('delivery_proof_stale','Registered saved donor changed.')
        elif 'donor' in proof:
            _fail('delivery_review_invalid','Registered donor requires explicit authenticated route opt-in; no silent vendor fallback.')
        self.recheck(proof)
        # Consume before inference. No caller-selected retry/reuse of accepted evidence.
        state_path.unlink()
        del self.pending[review['proof_id']]
        if recovery and _marker_matches(recovery['marker'],review['proof_id']):
            recovery['marker'].unlink(missing_ok=True)
        return proof

    @staticmethod
    def recheck(proof):
        try:
            unchanged=all(sha256_file(p)==proof['hashes'][k] for k,p in proof['paths'].items())
            if 'donor' in proof:
                unchanged=unchanged and sha256_file(proof['donor']['path'])==proof['donor']['descriptor']['donor_sha256']
        except OSError:
            unchanged=False
        if not unchanged:
            _fail('delivery_proof_stale','Worker-owned original stems changed.')
        if verify_exact_sum(**{'dry':proof['paths']['dry'],'bed':proof['paths']['bed'],'mixed':proof['paths']['original_mix']})!=proof['frames']:
            _fail('delivery_proof_stale','Original frame proof changed.')


def strict_gate(gate, source, output, expected, evidence_path=None):
    if (gate.transcriber is None or gate.speaker_verifier is None or
        gate.speaker_threshold!=.75 or gate.max_text_error!=0):
        _fail('delivery_qa_unavailable','Pinned exact transcript and .75 speaker QA required.')
    qa=gate.check(source,output,{'expected_transcript':expected,'identity_required':True})
    if evidence_path is not None:
        atomic_json(evidence_path,qa)  # preserve actual rejected readback without serving MP3
    checks=qa.get('checks',{})
    if (not qa.get('automatic_pass') or not normalized_tokens(expected)
        or normalized_tokens(checks.get('transcript',{}).get('observed',''))!=normalized_tokens(expected)
        or not checks.get('speaker',{}).get('passed')):
        _fail('delivery_qa_failed','Exact transcript or speaker identity failed for the qualified artifact.')
    return qa


def short_local_context(parameters, expected):
    """Derive fixed crop only for an authenticated central short-word review.

    Worker calls this after verification, using signed or authenticated nested
    parameters (never a caller-selected QA crop). Other edit shapes do not
    become subject to this experimental check.
    """
    p=parameters
    before,after=map(normalized_tokens,(p.get('segment_text',''),p.get('edited_segment_text','')))
    if (len(before)!=5 or len(after)!=5 or
        [i for i,(a,b) in enumerate(zip(before,after)) if a!=b]!=[2] or
        min(len(before[2]),len(after[2]))>3):
        return None
    full,edited=map(normalized_tokens,(p.get('source_text',''),expected))
    review=p.get('reviewed_span_words')
    if not isinstance(review,dict):
        _fail('delivery_local_review_invalid','Measured five-word review is required for local readback.')
    ix=review.get('source_token_start');words=review.get('words')
    def hits(tokens,needle):
        return [i for i in range(len(tokens)-len(needle)+1) if tokens[i:i+len(needle)]==needle]
    if (type(ix) is not int or hits(full,before)!=[ix] or hits(edited,after)!=[ix] or
        edited!=full[:ix]+after+full[ix+5:] or not isinstance(words,list) or len(words)!=5 or
        not all(isinstance(w,dict) and normalized_tokens(w.get('word',''))==[t] for w,t in zip(words,before))):
        _fail('delivery_local_review_invalid','Fixed local readback must match exactly one authenticated replacement.')
    def sample(value):
        try:
            if isinstance(value,bool) or not isinstance(value,(int,float,str)):
                raise ValueError()
            value=float(value)
            if not math.isfinite(value) or value<0:
                raise ValueError()
            return round(value*SAMPLE_RATE)
        except (TypeError,ValueError,OverflowError):
            _fail('delivery_local_review_invalid','Invalid measured local readback timing.')
    ranges=[tuple(sample(w.get(k)) for k in ('start','end')) for w in words]
    selected=tuple(sample(p.get(k)) for k in ('segment_start_seconds','segment_end_seconds'))
    changed=p.get('changed_span_words')
    if (not all(selected[0]<=a<b<=selected[1] for a,b in ranges) or
        any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])) or
        not isinstance(changed,list) or len(changed)!=1 or not isinstance(changed[0],dict) or
        normalized_tokens(changed[0].get('word',''))!=[before[2]] or
        tuple(sample(changed[0].get(k)) for k in ('start','end'))!=ranges[2]):
        _fail('delivery_local_review_invalid','Local readback timing disagrees with authenticated changed word or selection.')
    return {'sample_range':[ranges[0][0],ranges[-1][1]],'before':' '.join(before),'after':' '.join(after)}


def _paired_local_readback(folder, spec, gate, original_mix, d, e, m, decoded, authorized, run, *, strict_identity=False):
    """Secondary exact lexical check, using fixed source coordinates.

    A no-op original mix is encoded with the same settings, never served or
    confused with the candidate MP3. If any source control is unintelligible
    under the recognizer, the experimental check abstains instead of guessing.
    """
    report={'status':'not_completed','sample_range':spec.get('sample_range'),
            'checks':{},'human_listening':'unscored'}
    evidence=folder/'qualified-local-qa.json'
    def save():
        atomic_json(evidence,report)
    def local_check(tmp,name,samples,expected):
        path=tmp/(name+'.wav')
        _write_mono(path,samples[lo:hi])
        before_hash=sha256_file(path) if strict_identity else None
        result=gate.transcriber(path)
        if strict_identity and sha256_file(path)!=before_hash:
            _fail('delivery_artifact_changed','Fixed crop changed during context readback.')
        observed=result.get('text','') if isinstance(result,dict) else result
        ok=isinstance(observed,str) and normalized_tokens(observed)==normalized_tokens(expected)
        report['checks'][name]={'expected':expected,'observed':observed if isinstance(observed,str) else '',
                                'exact':ok,'wav_sha256':sha256_file(path)}
        save()
        return ok
    try:
        lo,hi=spec['sample_range']
        if (type(lo) is not int or type(hi) is not int or
            not 0<=lo<=authorized[0]<authorized[1]<=hi<=len(d)):
            _fail('delivery_local_review_invalid','Local readback does not cover the exact authorized edit.')
        with tempfile.TemporaryDirectory(prefix='local-readback-',dir=folder) as directory:
            tmp=Path(directory)
            before,after=spec['before'],spec['after']
            controls=[local_check(tmp,'source-dry-local',d,before),
                      local_check(tmp,'source-mixed-local',_read_mono(original_mix),before)]
            noop=tmp/'source-noop.mp3';noop_dec=tmp/'source-noop-decoded.wav'
            run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(original_mix),'-map','0:a:0','-map_metadata','-1',
                 '-ar','48000','-c:a','libmp3lame','-b:a','320k','-n',str(noop)])
            run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(noop),'-map','0:a:0','-ac','1',
                 '-ar','24000','-c:a','pcm_s16le','-n',str(noop_dec)])
            no_op=_read_mono(noop_dec)
            if len(no_op)!=len(d) or any(abs(x)>=32767 for x in no_op):
                _fail('delivery_local_qa_unavailable','Unchanged control does not survive the codec with valid PCM.')
            controls.append(local_check(tmp,'source-decoded-local',no_op,before))
            if not all(controls):
                _fail('delivery_local_qa_unavailable','Fixed local source or unchanged codec control is not independently exact.')
            checks=[local_check(tmp,'candidate-dry-local',e,after),
                    local_check(tmp,'candidate-mixed-local',m,after),
                    local_check(tmp,'candidate-decoded-local',decoded,after)]
            if not all(checks):
                _fail('delivery_local_qa_failed','Full transcript passed but the fixed local replacement or neighbor differs.')
        report['status']='exact_local_readback'
        save()
        return report
    except Exception as exc:
        report['status']='abstained'
        report['reason']=getattr(exc,'code',type(exc).__name__)
        save()
        raise


def qualify_mp3(folder, dry_edit, mixed, proof, review_word, gate, expected, *, authorized_samples=None, local_context=None, context_source_report=None):
    """Encode one final MP3 and decode it once to the canonical PCM QA format."""
    MixProofRegistry.recheck(proof)
    d,e,b,m,o=map(_read_mono,(proof['paths']['dry'],dry_edit,proof['paths']['bed'],mixed,proof['paths']['original_mix']))
    if not all(len(x)==proof['frames'] for x in (d,e,b,m,o)):
        _fail('delivery_pcm_failed','Sample count changed.')
    # Only changed word authorized; the reviewed context does not authorize retiming neighbors.
    lo,hi=(round(float(review_word[k])*SAMPLE_RATE) for k in ('start','end')) if authorized_samples is None else authorized_samples
    if not 0<=lo<hi<=len(d) or d[:lo]!=e[:lo] or d[hi:]!=e[hi:] or d[lo:hi]==e[lo:hi]:
        _fail('delivery_pcm_failed','Changed word bounds or unchanged dry neighbors failed.')
    if (m[:lo]!=o[:lo] or m[hi:]!=o[hi:] or any(x+y!=z for x,y,z in zip(e,b,m))):
        _fail('delivery_pcm_failed','Original bed or unchanged mix samples failed.')
    folder=Path(folder)
    full_context=context_source_report is not None
    if full_context and (not local_context or local_context['sample_range']!=[lo,hi] or context_source_report.get('status')!='exact_source_controls'):
        _fail('delivery_local_review_invalid','Exact authorized context and successful source controls required.')
    if full_context and any(abs(x)>=32767 for pcm in (d,e,b,m,o) for x in pcm):
        _fail('delivery_pcm_failed','Full-sentence context rejects PCM at either clipping rail.')
    initial_hashes=(sha256_file(dry_edit),sha256_file(mixed)) if full_context else None
    strict_gate(gate,proof['paths']['dry'],dry_edit,expected,folder/'qualified-dry-qa.json')
    target=folder/'qualified.mp3';decoded=folder/'qualified-decoded.wav'
    proc_hash=sha256_file(mixed)
    def run(args):
        return subprocess.run(args,check=True,capture_output=True,text=True,timeout=90)
    try:
        run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(mixed),'-map','0:a:0','-map_metadata','-1',
             '-ar','48000','-c:a','libmp3lame','-b:a','320k','-n',str(target)])
        target_hash=sha256_file(target)
        meta=json.loads(run(['ffprobe','-v','error','-show_entries','stream=codec_name,sample_rate,channels,bit_rate:format=duration',
                             '-of','json',str(target)]).stdout)
        s=meta['streams'][0];duration=float(meta['format']['duration'])
        if (s['codec_name']!='mp3' or int(s['sample_rate'])!=48000 or s['channels']!=1
            or int(s['bit_rate'])!=320000 or not math.isfinite(duration)
            or abs(duration-len(d)/24000)>.15):
            _fail('delivery_codec_failed','Qualified MP3 format or duration mismatch.')
        run(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(target),'-map','0:a:0','-ac','1',
             '-ar','24000','-c:a','pcm_s16le','-n',str(decoded)])
        res=_read_mono(decoded)
        if len(res)!=len(d):
            _fail('delivery_codec_failed','Decoded MP3 frame count mismatch.')
        if any(abs(x)>=32767 for x in res):
            _fail('delivery_codec_failed','Decoded MP3 clips at PCM full scale.')
        decoded_hash=sha256_file(decoded) if full_context else None
        qa=strict_gate(gate,proof['paths']['dry'],decoded,expected,folder/'qualified-decoded-qa.json')
        local_qa=(_paired_local_readback(folder,local_context,gate,proof['paths']['original_mix'],d,e,m,res,(lo,hi),run,strict_identity=full_context)
                  if local_context is not None else None)
        full_context_qa=None
        if full_context:
            from .full_sentence_context import postflight_full_sentence
            full_context_qa=postflight_full_sentence(folder,dry_edit,mixed,decoded,proof,gate,expected,local_context,context_source_report)
            if (sha256_file(dry_edit),sha256_file(mixed))!=initial_hashes or sha256_file(decoded)!=decoded_hash:
                _fail('delivery_artifact_changed','Context processing or decoded artifact changed during QA.')
        MixProofRegistry.recheck(proof)
        if sha256_file(target)!=target_hash or sha256_file(mixed)!=proc_hash:
            _fail('delivery_artifact_changed','Encoded or processing artifact changed during QA.')
        return {'format':'mp3','output_path':str(target),'mp3_sha256':target_hash,
                'processing_wav_path':str(mixed),'processing_wav_sha256':proc_hash,
                'decoded_sha256':sha256_file(decoded),'decoded_frame_count':len(res),
                'decoded_qa':qa,**({'local_context_qa':local_qa} if local_qa is not None else {}),
                **({'full_context_qa':full_context_qa,'context_resynthesis':True} if full_context else {}),
                'original_stem_sha256':proof['hashes'],
                'unchanged_outside_interval_pcm_exact':True,'original_bed_bit_exact_in_lossless_mix':True,
                'sample_range':[lo,hi],'lossy':True,'human_listening':'unscored',
                'sample_rate':48000,'channels':1,'bitrate_requested_kbps':320,'duration_seconds':duration}
    except Exception:
        target.unlink(missing_ok=True)
        raise
