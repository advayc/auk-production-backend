"""Research-only donor fallback. Do not use this for source or final-output QA."""


def exact_context_guard(expected, observed, inner):
    """Permit a local ASR discrepancy exclusively in audio that will be discarded.

    The caller must independently transcribe the inner crop plus the intact edge. A three-word
    anchor stays exact and unique; a single edge may have a bounded one-to-two word
    mismatch. The opposite edge must match exactly, and source/output QA stays exact.
    """
    def occurrences(tokens, pattern):
        return [j for j in range(len(tokens)-len(pattern)+1)
                if tokens[j:j+len(pattern)] == pattern]

    if len(inner) != 3 or not all(inner):
        return None
    e, o = occurrences(expected, inner), occurrences(observed, inner)
    if len(e) != 1 or len(o) != 1:
        return None

    def one_local_mismatch(a, b):
        while a and b and a[0] == b[0]:
            a, b = a[1:], b[1:]
        while a and b and a[-1] == b[-1]:
            a, b = a[:-1], b[:-1]
        return len(a) == 1 and 1 <= len(b) <= 2

    a,b=e[0],o[0]
    left=(expected[:a],observed[:b])
    right=(expected[a+3:],observed[b+3:])
    if left[0] and left[0]==left[1] and one_local_mismatch(*right):
        return left[0]+inner
    if right[0] and right[0]==right[1] and one_local_mismatch(*left):
        return inner+right[0]
    return None
