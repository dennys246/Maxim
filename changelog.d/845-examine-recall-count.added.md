- The sim's `report.json` gains `examine_recall_line_count`, the recall lines the `examine` tool showed (#845). The
  tool returns the count in its result's `metadata` (never in `output`, so the model's follow-up text is unchanged),
  the recorder copies it onto the action record together with `ran_as`, the tool the call ran through its alias
  (`look`, `inspect`, `observe`, `look_at` and `investigate` run `examine`), and the report sums it over every call
  that ran as `examine`. The sum is `null` when such a call carries no valid count, so a lost count is never read as
  zero. The B4 harness copies it into each row (B4 prerequisite 7b-2), where it used to be countable only from
  `actions.jsonl` text cut at 1,000 characters.
