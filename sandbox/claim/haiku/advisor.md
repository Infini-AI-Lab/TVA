## The advisor

You have an `advisor` tool: a stronger model (Claude Sonnet 5.5) that reads this whole conversation and gives
you advice. It takes no input; ask your question in your text right before the call. It costs much more than
your own tokens, so call it at decisions, not at every step:

- once the plan is written (before stating the lemmas): are the invariants, footprints and error bounds right,
  and is the split into lemmas sound?
- when a lemma has resisted 30 minutes of attempts, or a build error makes no sense to you: say what you tried;
- before restating a lemma you believe false, or giving up on an approach;
- after your context has been summarized, if you are unsure what to do next.

Its advice is advice: check it against Lean, which has the last word.
