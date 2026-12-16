# Results on the public test split (700 questions, 4 match halves)

Scored with the official SoccerNet scorer (`third_party/scoring.py`, fetched by `scripts/fetch_data.sh`).
Score = mean of the six subcategory accuracies. Text-only runs used CPU, option-letter scoring, no video.

| Subcategory (questions) | Random | Qwen2.5-1.5B text | Qwen3-4B-2507 text | Official text baseline |
| --- | --- | --- | --- | --- |
| counting (84) | 25.0 | 25.00 | 32.14 | 36.90 |
| recall_event_time (200) | 25.0 | 34.50 | 42.50 | 26.00 |
| recall_event_player (129) | 25.0 | 27.13 | 29.46 | 44.96 |
| event_team (118) | 50.0 | 50.00 | 52.54 | 48.31 |
| event_player (130) | 25.0 | 31.54 | 28.46 | 43.08 |
| causal reasoning (39) | 25.0 | 30.77 | 38.46 | 51.28 |
| **Score** | **29.17** | **33.16** | **37.26** | **41.76** |

Notes
* The official baseline's predictions come from `data/test_submission.json` in the SoccerNet repository
  (a closed API model, text only).
* Text-only models answer `event_player` and `recall_event_player` from football knowledge
  (who usually takes corners for a club), which is why a larger closed model does better there. Video is
  needed to go beyond that.
* The video pipeline has been smoke-tested end to end on a synthetic clip with Qwen3-VL-2B (all five
  strategies run, cutoff guard active). It has not been scored on real match video yet.
