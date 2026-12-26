# artifacts

[riichi_screens.json](riichi_screens.json) contains aggregate counts and paired wall moments from
three completed self-generated panels. [Recompute their intervals](../SETUP.md#8-recompute-the-riichi-screens)
without game logs or model weights.

Build the following local feature table only from logs you have permission to use.

| File | Contents | Built by |
| --- | --- | --- |
| `deal_in_table_v0.json` (gitignored) | Deal-in rate against a riichi, bucketed by tile class, safety class and turn. Used for the v5 defence channels. | [`scripts/build_deal_in_table.py`](../scripts/build_deal_in_table.py) with `--out artifacts/deal_in_table_v0.json` |
