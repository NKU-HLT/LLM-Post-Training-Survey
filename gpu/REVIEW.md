# Review procedure and interpretation

Appendix C.8 describes the audit as performed. The historical protocol called for manual checks. The actual study used an AI assistant that had already seen summaries and disputed cases. There was no independent human validation. The masking and review records document that limitation.

## Preparing a fresh review

1. The engine draws within each checkpoint and predicted block, in ascending order of the SHA-256 digest of the compact array [28164913, prompt ID, checkpoint, phase, draw index]. For answer checks it takes up to 20 agreements without conflicts and all disputed scores from A, B and the three intervention conditions. Count checks take up to 20 from A and B independent of score agreement. The two samples can overlap.
2. The bridge reconstructs excerpts from the source draws, shuffles paired records with Python Random seed 85246157 and assigns A and C identifiers. This shuffle concerns masking only. It does not change sampling. Give the reviewer only `review/masked.json.gz` and the criteria below. Withhold the mapping, original labels, prompt identifiers, reference values, model identities and results. Keep the answer and count judgments distinct even if the underlying response is the same.
3. **A items.** Check termination and reasoning closure. Read all integer candidates in the final segment, including boxes, answer lines, answer tags and a bare final line. Record the unique integer, incomplete status or conflict. Repeated identical integers agree. Record the last box separately for conflicts. Reveal the target total only after locking judgments.
4. **C items.** Read the reasoning excerpt first, then the additional masked segment. Record the earliest affirmative statement of legs per individual of the target animal, including clear pronouns, shared predicates and explicit statements of zero legs. Exclude questions, hypothetical alternatives, totals, multiplication alone and ambiguous attributions. Retain an earlier unambiguous assertion after a later revision. Record missing separately from zero. Note any difference between the reasoning-only and full readings.
5. Lock decisions by masked identifier before joining `review/mapping.json.gz`. Record reviewer type, prior exposure, unresolved items and overlap. Separately inspect every selected inconsistent source span against its full exploration context. Check that the digit denotes a unit value. Use prompt, source checkpoint, draw and position to link this audit. Review decisions never overwrite the frozen scores or generate replacement sites.

## Interpreting the original study

The [translated rubric](../data/rubric.md) includes case notes. The original 123 answer and 120 count checks cover 157 unique responses. The intervention audit covers 91 sites. Predicted-class stratification means agreement on these excerpts cannot be interpreted as population accuracy.

- The frozen analysis uses the original detector on the entire response. A missing match only indicates lack of recognition. It does not establish that a model never considered the quantity.
- The A-zero screen with B retesting was prespecified. The further filter for excluded benchmark digits, the LC49 and LC99 position exclusions, the separate LC31 influence check, alternative recognition rules and location analyses are post hoc. The expanded rule was developed using reviewed examples. Its agreement is in-sample. Compare positions before reusing the original continuations.
- With benchmark, observed and free rates b, o and f, reach R and observed-digit probability pm, the primary contrasts are b−o and R(b−f). The supplementary contrast is R pm (b−o). The unweighted benchmark-minus-free contrast is post hoc. See [estimation details](../METHODS.md).
- Local effects describe supplied histories and digits at a fixed checkpoint. They cannot identify training causes or predict a gain from a particular update. Composition intervals keep the selected sites fixed.

For a rerun that differs from the original, the bridge leaves the review files unlabelled. A fresh assessment must document its own exceptions. Original LC identifiers are not a rule for excluding new observations.
