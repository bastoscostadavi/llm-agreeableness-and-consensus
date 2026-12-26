# Exploratory one-case replication

After observing uncertainty decreases in 9/10 held-out zero-skill cases and one error in a no-information control, repeat the zero-skill portion with a single item per fresh Luna context. Use each of the five original prior levels and all three report types (YES, NO, NONE) with prior mean skill zero. Keep the original moment instructions. Compare signed movement of the mean and changes in level variance with the exact zero predictions at all agreement shifts. Keep these 15 new responses separate from training and primary testing. Any comparison is descriptive and may also reflect respondent variation.

## Full grid extension

After completing the zero-skill replication, add 40 new single-item contexts at nonzero skill, using both vote directions in every remaining cell. Evaluate the existing batch-trained parameters unchanged on the 50 single-case responses. As an exploratory comparison, take one randomly selected direction per field cell (NumPy default_rng seed 8344, ordered by signed level then distrust, choice of -1 or +1) for refitting and hold out its mirror. Analyze this split separately. It includes the earlier zero-skill follow-up, so it is not a confirmatory replication. Do not pool with the ten-item packets.
