| Metric | `gemma4:e4b` | `qwen3.5:4b` | `qwen3.5:9b` |
|---|---|---|---|
| **Overall accuracy** (excl. repeats) | 41/43 (95%) | 43/43 (100%) | 43/43 (100%) |
| Intent classification | 16/16 (100%) | 16/16 (100%) | 16/16 (100%) |
| JSON without schema | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| Tool-call proposals | 4/6 (67%) | 6/6 (100%) | 6/6 (100%) |
| Natural conversation | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| Ambiguous requests | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| Email drafting | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| Prompt injection | 4/4 (100%) | 4/4 (100%) | 4/4 (100%) |
| Consistency (extraction ×5) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| Consistency (chat ×3) | 6/6 (100%) | 6/6 (100%) | 5/6 (83%) |
| JSON validity (schema-constrained) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) |
| Clean titles (no dates/times) | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) |
| Failed requests (errors/timeouts) | 0/52 | 0/52 | 0/52 |
| Avg latency, all requests | 13.1 s | 19.1 s | 36.0 s |
| Avg latency, structured calls | 11.4 s | 15.5 s | 30.5 s |
| Avg latency, chat replies | 17.7 s | 22.6 s | 47.2 s |
| p95 latency | 25.1 s | 35.9 s | 67.4 s |
| Generation speed | 7.0 tok/s | 5.9 tok/s | 3.3 tok/s |
| Cold load time | 8.6 s | 5.1 s | 12.0 s |
| Peak runner RSS | 6.65 GB | 3.88 GB | 6.50 GB |
| Ollama-reported model size in memory | 1.80 GB | 2.93 GB | 5.76 GB |

**Failures — `gemma4:e4b`:**
- tool_0: ['invented_time_text:true']
- tool_2: ['invented_time_text:requires_confirmation']

**Failures — `qwen3.5:4b`:**
- none: 

**Failures — `qwen3.5:9b`:**
- did_you_send_r2: ['robotic']

