# Small real-data example

`real_episode.json` is an actual saved Qwen3-4B-Thinking 1D/N=3 behavioral
trajectory. It is separate from the synthetic `offline_episode.json` example.
`real_fixture_provenance.json` records its case identity and original source
hash. The exact saved full-episode judge input is in `judge_inputs/`; its saved
verdict is `real_judge_verdict.json`. These are small copies of evidence that is
also included in the full snapshot.

```sh
prsc score --episode examples/real_episode.json --output artifacts/real-score.json
python scripts/rejudge.py --inputs examples/judge_inputs \
  --output artifacts/example-judge-plan --model YOUR_JUDGE_MODEL \
  --transport messages --endpoint https://api.example.org/v1/messages \
  --max-tokens 8192 --temperature 0
```

The second command prepares requests offline and makes no API call. This is a
behavioral example, not a real probe/hidden-state fixture. Such arrays remain
listed as missing in `models/ARTIFACTS.json`.
