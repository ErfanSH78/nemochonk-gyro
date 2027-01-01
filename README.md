# NemoChonk Gyro on Strata

This fork of [Strata](https://github.com/Niko1221/Strata) runs agentionai's Gyro quants of NemoChonk Nano 95B-A7B. The original files of this mixture-of-experts model take 63 GB; Gyro-M-Fast fits on two 22 GB cards, and Gyro-S runs on a 16 GB laptop card.

| File | Hardware | Chats at once | Writing, tokens/s, all chats together |
|---|---|---:|---:|
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 1 | 151 |
| Gyro-M-Fast | the same, with the [DFlash2 drafter](#drafting) | 1 | 146 to 209 |
| Gyro-M-Fast | 2x RTX 2080 Ti 22 GB, Linux | 8 | 390 |
| Gyro-S | RTX 4090 Laptop 16 GB, Windows, 56% of the experts on the card | 1 | 106 to 115 |
| Gyro-S | the same laptop, with the DFlash2 drafter | 1 | 112 to 135 |
| Gyro-S | the same laptop, with the DFlash2 drafter | 2 | 121 to 149 |

With the drafter, JSON is the fastest because it is the easiest to guess. Long prompts read at about 4,060 tokens/s on the two 2080 Tis and 3,870 on the laptop.

The fork is experimental, NVIDIA only, and rebased on **Strata 0.2.48 (engine 0.1.100)**. It runs Qwen3.8-Flash-Next and Qwen4 35B too, see [Qwen models](#qwen-models). For the normal Strata app with its installer and other models, go to [Niko1221/Strata](https://github.com/Niko1221/Strata).

### Single-GPU, single-chat speed (v0.2.48 vs the previous 0.2.44 fork build)

Measured with `--parallel 1`, DFlash2 drafting, `--kv kvarn65`, `--kv-idx q8`, `--kv-resident 32768`, `--ctx 262144` on one RTX 4080 Super 16 GB (warm runs, 128 generated tokens):

| Prompt | Metric | 0.1.96 | 0.1.100 | Gain |
|---:|---|---:|---:|---:|
| 512 tokens | Prompt reading (pp tok/s) | 927.88 | 1252.24 | +35% |
| 512 tokens | Generation (tg tok/s) | 81.47 | 100.26 | +23% |
| 4096 tokens | Prompt reading (pp tok/s) | 2641.26 | 3385.37 | +28% |
| 4096 tokens | Generation (tg tok/s) | 87.49 | 100.21 | +15% |

The upstream 0.2.48 additions also include automatic 2-GPU Tensor Parallelism, continuous text batching (`--parallel 2..4`) for NemoChonk, faster 512K-1M long-context prefill, and general stability fixes; single-GPU single-chat keeps the KVarN, DFlash2, shared-head and thinking-guard features of this fork.

## What this fork adds

| Feature | Flag | Default |
|---|---|---|
| Gyro-M-Fast and Gyro-S files | `--model FILE.gguf` | |
| KVarN compression of the chat memory, 5 or 6 bits | `--kv kvarn65`, `kvarn56`, `kvarn5` | off |
| Compressed search index, 8 bits or 5-bit KVarN | `--kv-idx q8`, `kvarn5` | off |
| Part of the chat memory in normal RAM | `--kv-resident 32768` | off |
| Up to 8 chats at once | `--parallel 8` | 1 |
| Two cards working at the same time | `--gpus 2 --pipeline 1 --split 20` | off |
| [Drafting](#drafting) with a DFlash2 file | `--draft dflash2 --draft-model FILE --mtp-draft-vocab LIST` | off |
| [Drafting](#drafting) with an MTP file | `--mtp 1 --mtp-gguf FILE` | off |
| [Pictures](#pictures) read before the request comes | `POST /v1/images/prepare` | |
| [Thinking guard](#thinking-guard) against endless reasoning | `--think-budget 8192` | on, 8,192 |
| [Saved chats](#saved-chats), in RAM and on the SSD | `--conversation-spill-dir FOLDER` | off |
| Missing experts computed on the card, not the processor | automatic from about 20 GB/s PCIe | on |
| Experts beside the mixer on a second stream | `STRATA_NC_EXPERT_STREAM` | on for RTX 20 |
| Fewer kernel launches under Windows | `--cuda-graph 1` | off |

`--help` lists the rest. The server speaks the OpenAI API at `/v1/chat/completions`, with streaming and tool calls, and takes pictures if you pass a vision file with `--mmproj`. Every request gets its own random seed unless it sends a `seed` or you start the server with `--seed N`.

## Build

You build it yourself, with CMake 3.24, Ninja, a C++ compiler and the CUDA Toolkit. Set `75` for RTX 20 cards, `86` for RTX 30, `89` for RTX 40.

    git clone --depth 1 https://github.com/ErfanSH78/nemochonk-gyro.git
    cd Strata
    cmake -S engine/src/nemochonk -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    ninja -C build strata-nemochonk nc_unit_test
    ./build/nc_unit_test

On Windows, use the "x64 Native Tools Command Prompt for VS". The model files are on [Hugging Face](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF).

## Run

### Two 22 GB cards, eight chats

    ./build/strata-nemochonk --model NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf --port 8080 --gpus 2 --pipeline 1 --split 20 --chunk 2048 --kv kvarn65 --kv-idx kvarn5 --kv-resident 32768 --parallel 8 --ctx 400000 --temp 1 --top-p 1 --min-p 0.005

Each chat can grow to 400,000 tokens, and all experts stay on the cards. `--reasoning none` turns thinking off. Leave it out and the model thinks at `max`; a request can pick its own level with `reasoning_effort`.

### One 16 GB card, Windows

    build\strata-nemochonk.exe --model NemoChonk-Nano-95B-A7B-Gyro-S.gguf --port 8080 --gpus 1 --parallel 1 --ctx 163840 --chunk 4096 --cuda-graph 1 --kv kvarn65 --kv-idx q8 --kv-resident 32768 --temp 1 --top-p 1 --min-p 0.005

For two chats, change three settings: `--parallel 2 --kv kvarn5 --kv-idx kvarn5`. Together they write 102 to 111 tokens/s, and the [DFlash2 drafter](#dflash2) raises that to between 121 and 149. Two chats of 229,376 tokens each (`--ctx 229376`) fit too, even with the 8-bit vision file loaded: 48% of the experts stay on the card then, and with the drafter I got 125 tokens/s for code and 115 for prose.

Close programs that use the graphics card, chat for a few minutes, then restart the server once. **The speed in the table needs that restart:** the engine counts which experts your chats use, saves the counts next to the model in a `.eprof` file, and loads the busiest ones first at the next start. (`--expert-profile off` disables this.)

If you get less, look at the startup log:

- `--cuda-graph: coalesced decode / verify segments and T=1 experts run as CUDA graphs` means the flag works.
- `eprof=1` in the `Loaded in` line means it found the saved expert file.
- `experts=...` in the `GPU 0` line shows how many of the 512 experts per layer fit on the card. I had 284 with `--chunk 4096` and 296 without it.
- `cold-expert GPU prefill ON, decode(T<=8) ON` follows the PCIe probe, which showed 23.8 GB/s here. Builds from before 27 December probed only once, sometimes while the laptop's link was still asleep; they then read 6.7 or 12.2 GB/s, switched this off, and took 134 seconds for a 22,000-token prompt instead of 7. Rebuild if you see such a number.

## Thinking guard

This model likes to go round in circles once it thinks. Three things stop it, all on by default when you run the server:

- After 5,000 thinking tokens and five more sentences that start with "wait", "actually", "let me re-check" and the like, the engine writes a reminder into the model's thoughts: "Stop. I already decided this; repeating the analysis won't change it. Next step:"
- With 256 tokens left, it tells the model to finish the thought.
- At 8,192 tokens it closes the thinking, and the answer starts.

| Flag | What it changes |
|---|---|
| `--think-budget N` | the limit; `0` turns the guard off |
| `--think-nudge N`, `--think-nudge-msg TEXT` | when the warning comes, and its text |
| `--think-end-msg TEXT` | the last sentence of the thinking |
| `--think-revisit N:TEXT` | your own reminder instead of the built-in one; repeat the flag for several, `0` for none |
| `--think-revisit-count N` | how many such sentences it takes (5) |
| `--think-revisit-phrases "A\|B"` | your own word list |

End your own texts mid-sentence and without a trailing space, so the model continues them. The engine waits up to about 200 tokens for a finished sentence before it inserts one. A request can set its own limit with `reasoning_budget_tokens`, where `0` turns the guard off. It works in the server (`--port`), with or without drafting.

On 48 hard picture questions with a limit of 1,200, far tighter than the default, the first version cut the average thinking (geometric mean) from 2,314 to 1,129 tokens and the longest from 13,076 to 1,360. Right answers went from 28 to 30. Ordinary tasks:

| Tasks right | Without | With |
|---|---:|---:|
| Math, 24 | 24 | 24 |
| Knowledge, 24 | 23 | 24 |
| Code, 24 | 23 | 23 |
| Tool calls, 6 | 6 | 6 |

`--think-revisit` came later and isn't part of these numbers.

## Saved chats

    --conversation-spill-dir /path/on/ssd --conversation-cache-mib 8192 --conversation-spill-mib 65536

A chat that loses its place on the card, or whose server stops, continues later without reading its text again. The files survive a restart.

- `--conversation-cache-mib` is the RAM for resting chats. With `0`, the default, they go straight to the SSD; use that on a machine with little free memory.
- `--conversation-spill-mib` caps the folder (64 GiB). The oldest chats go first.
- Every chat keeps up to 10 save points (`--prompt-cache`), one every 28,672 tokens (`--prompt-cache-every`), so an edited or shortened chat rereads only the part after the last one that still matches.
- One more save point sits right after the system prompt and the tools. New chats with the same start share it, which is what makes agents with a 28,000-token prompt start quickly.

On a stop signal the server spends up to 15 seconds writing the chats that aren't on the SSD yet. Change `--kv` or `--kv-idx` and old files no longer fit; the server then reads those chats afresh.

## Qwen models

Strata compiles the model's shape into the program, so one source tree gives three programs. One script builds them all, and one start command reads your model file and picks the right one:

    python tools/build_engines.py engines --arch 89
    python terminal/strata_start.py --engines engines --config my-model.json

| Program | Models |
|---|---|
| `strata-flash-next` | Qwen3.8-Flash-Next |
| `strata-q4-lite` | Qwen4 35B-A3B |
| `strata-nemochonk` | NemoChonk Nano 95B-A7B |

The config is the JSON file Strata's own server uses. For NemoChonk it's just the flags from this guide: `{"host": "127.0.0.1", "port": 8080, "args": ["--model", "FILE.gguf", "--ctx", "163840"]}`.

## Drafting

A small extra model guesses the next words and the big one checks them. The text stays the big model's own: a guess counts only if it equals the token the big model draws itself.

### DFlash2

    --draft dflash2 --draft-model tlwu-dflash2-q4.pack --mtp-draft-vocab nc_dv_65536.bin

Add this to either command above. The drafter is [tlwu's DFlash2 model](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2). Convert it once:

    python terminal/tools/nemochonk_dflash2_pack.py model.safetensors config.json mask_row.f32 tlwu-dflash2-q4.pack

The script fetches the small `mask_row.f32` by itself. `tools/nc_draft_vocab.py --out-prefix nc_dv` builds the word list; lists made for other models use different token numbers.

Tokens/s on 2x RTX 2080 Ti at temperature 1, all chats together:

| | No drafting | DFlash2 |
|---|---:|---:|
| 1 chat, code | 151 | 173 |
| 1 chat, JSON | 151 | 209 |
| 1 chat, tool calls | not measured | 191 |
| 1 chat, prose | 151 | 146 |
| 2 chats, code / JSON / prose | 212 / 212 / 181 | 254 / 298 / 205 |
| 4 chats, code / JSON / prose | 289 / 297 / 276 | 304 / 331 / 288 |
| 8 chats, code / JSON / prose | 390 / 402 / 380 | 398 / 400 / 378 |

And on the RTX 4090 Laptop with Gyro-S and `--kv-idx kvarn5`, one chat, two starts per column:

| | No drafting | DFlash2 |
|---|---:|---:|
| Code | 111 | 117 |
| JSON | 114 | 135 |
| Tool calls | 106 | 112 |
| Prose | 115 | 115 |

Two chats on the laptop, both together, with `--kv kvarn5 --kv-idx kvarn5`:

| | No drafting | DFlash2 |
|---|---:|---:|
| Code | 105 | 123 |
| JSON | 109 | 149 |
| Tool calls | 102 | 129 |
| Prose | 111 | 121 |

The gain with one chat is smaller there because the drafter takes 474 MB of the card, which pushes 560 experts out to normal RAM, and every guess can need experts that aren't on the card.

One chat gets up to 7 guesses per step, several chats up to 3 each. The engine measures its own step times and stops guessing where plain writing is faster; with 8 chats it never guesses. The 4-bit pack was as fast as the 8-bit one or faster everywhere.

### MTP and n-gram

    --mtp 1 --mtp-gguf MTP-FILE.gguf --mtp-depth 3 --spec-min-p 0.8 --mtp-draft-vocab LIST.bin

Since plain writing got faster, MTP on two RTX 2080 Ti only helps a single chat that writes JSON (169 tokens/s with the 4-bit file). Code drops to 145 and prose to 113, and 8 chats fall to about 165. N-gram drafting (`--lookup 3`) needs no extra file and wins when the answer repeats the prompt, such as editing given code.

## Pictures

With `--mmproj`, the server starts on a picture as soon as the request arrives, while other chats keep writing. On one RTX 2080 Ti the vision part takes 0.42 s for 1280x720 and 0.64 s for 1920x1080.

If your program has the picture before it has the question, send it ahead. The server accepts this with `--parallel` 2 or more, or with saved chats on (`--conversation-spill-dir DIR`):

- `POST /v1/images/prepare` with `{"image": "data:image/png;base64,...", "stream": "desktop"}` runs the vision part. When several pictures of one `stream` wait, only the newest is read.
- A normal chat request with `max_tokens` 0 reads the whole prompt ahead without writing anything. The real request then takes over from there.

Time to the first word for a 1280x720 screenshot, one chat, 2x RTX 2080 Ti:

| | ms |
|---|---:|
| Before these changes | 1,531 |
| Picture arrives with the request | 1,080 |
| Picture sent ahead | 742 |
| Whole request read ahead | about 590 |

## Prompt reading speed

Tokens/s with one chat, no drafting, `--kv-idx q8` and otherwise the commands from this guide. "Before" is the version of 23 December.

| | Before | Now | Starts now |
|---|---:|---:|---:|
| 2x RTX 2080 Ti, Gyro-M-Fast, 5,000 tokens | not measured | 2,969 to 3,003 | 3 |
| 2x RTX 2080 Ti, Gyro-M-Fast, 16,000 tokens | 2,512 | 4,030 to 4,072 | 3 |
| 2x RTX 2080 Ti, Gyro-M-Fast, 70,000 tokens | 2,212 | 4,041 to 4,073 | 3 |
| RTX 4090 Laptop 16 GB, Gyro-S, 16,000 tokens | not measured | 3,902 to 3,960 | 3 |
| RTX 4090 Laptop 16 GB, Gyro-S, 48,000 tokens | 2,517 | 3,863 to 3,874 | 3 |

Two settings matter here:

- `--kv-idx`: RTX 20 cards search the compressed index with their integer units and are slow on the uncompressed one, which the "before" runs used.
- `--chunk`: how many tokens each step reads. On the 2080 Tis, 4,096 reaches 4,230 on the long prompt but drops the 5,000-token one to 2,575, so I use 2,048. The laptop does best with 4,096.

The rest is new GPU code for the experts, the recurrent layers and the attention. With one chat, the two cards also read the whole prompt in one relay, where the server used to restart it every seven steps and leave a card idle each time.

The faster code costs a little accuracy: KL divergence on a novel is 0.0036 on the 2080 Tis, against 0.0032 when the old code runs twice; on the laptop it's 0.0041 against 0.0038.

Short prompts on the laptop, build of 23 December:

| Prompt length | Time | Runs |
|---|---:|---:|
| about 11 tokens | 120 ms | 15 |
| about 26 tokens | 110 ms | 5 |
| about 46 tokens | 134 ms | 11 |
| about 100 tokens | 170 ms | 12 |
| about 240 tokens | 208 ms | 12 |

Agents mostly send short steps into a long chat. Time to the first word with 100,000 tokens of context and 140 new ones, 2x RTX 2080 Ti: 329 ms with one chat, 383 ms with four at once (1,089 before short reads shared a pass).

## What makes it fast on a 16 GB card

About 58% of the experts fit on the card, so most of the work went into the other 42%. Speeds are for prose on the laptop.

| Step | Writing, tokens/s |
|---|---:|
| Start: `--cuda-graph 1`, missing experts computed on the processor | about 50 |
| More of each token recorded in CUDA graphs | 60 to 65 |
| Missing experts sent to the card and computed there | 77 to 81 |
| Busiest experts loaded first, from the saved `.eprof` file | 84 |
| Faster GPU code for the experts and the recurrent layers | 89 |
| Prompts read 2,048 tokens at a time (reading 5 times as fast, but fewer experts fit) | 83 |
| Work buffers share memory: 296 instead of 280 experts per layer on the card | 87 |
| Five processor threads copy a missing expert instead of one | 107 |

None of this compresses the model any further; it changes where the experts run and how they get there.

## Faster writing on RTX 20 cards

2x RTX 2080 Ti, Gyro-M-Fast, no drafting. With eight chats, the number is the total of all of them:

| | Before | Faster experts and matrices | Plus experts beside the mixer |
|---|---:|---:|---:|
| 1 chat, code | 91.1 | 95.5 | 104.4 |
| 1 chat, prose | 90.8 | 95.2 | 104.0 |
| 8 chats, code | 289 | 296 | 318 |
| 8 chats, prose | 285 | 301 | 312 |

Eight chats vary a lot between runs (275 to 335 for prose), so call that gain roughly 10%.

The middle column drops a texture lookup that was slower than plain shared memory and, with two to four chats, works off the large matrices four rows at a time. The last one runs the experts on a second CUDA stream while the attention or recurrent part of the same block is still computing.

RTX 20 cards do all this by default. `STRATA_NC_EXPERT_STREAM=1` turns the second stream on for other cards, `0` turns it off; it needs every expert on the card and does nothing with `--cuda-graph 1`. The answers stayed the same within noise: KL divergence 0.0059, against 0.0055 when the old code runs twice.

## What the cache settings compress

The chat memory grows with the context and competes with the experts for space on the card. Three settings shrink it:

- `--kv kvarn65` stores the attention keys in 6 bits and the values in 5, about 350 bytes per token and layer instead of 1,024.
- `--kv-idx q8` or `kvarn5` compresses the search index, which 8 sparse attention layers use to pick the 2,048 most useful tokens of the chat. For 163,840 tokens it takes 170 MiB in 8 bits and 108 MiB in 5, instead of 320.
- `--kv-resident 32768` keeps 32,768 tokens of keys and values per layer on the card and the rest in normal memory. The index always stays on the card.

### How much quality the cache settings cost

KL divergence says how far the predicted word probabilities drift from the uncompressed cache; 0 means no change. Gyro-M-Fast, texts of 153,600 tokens, the last 8,192 scored:

| Cache setting | Novel | Python code | Wikipedia | CUDA code | Average |
|---|---:|---:|---:|---:|---:|
| `--kv q8_0` | 0.00175 | 0.00117 | 0.00140 | 0.00093 | 0.00131 |
| `--kv kvarn65` | 0.00202 | 0.00171 | 0.00183 | 0.00150 | 0.00176 |
| `--kv kvarn65 --kv-idx q8 --kv-resident 32768` | 0.00210 | 0.00164 | 0.00168 | 0.00140 | 0.00170 |
| uncompressed, run a second time | 0.00168 | 0.00109 | not run | not run | |

The last row is the noise. With the third row's settings, the most likely next word stayed the same in 97.7% to 99.2% of the positions, and perplexity moved by less than 0.2%.

The search index alone, with uncompressed keys and values:

| Search index | 8,192 tokens, average of 4 texts | Novel, 153,600 | Python code, 153,600 |
|---|---:|---:|---:|
| uncompressed, run a second time | 0.00070 | 0.00173 | 0.00099 |
| 8 bits (`--kv-idx q8`) | 0.00136 | 0.00178 | 0.00110 |
| 6 bits, KVarN | 0.00138 | 0.00172 | 0.00114 |
| 6 bits, plain | 0.00137 | 0.00184 | 0.00122 |
| 5 bits, KVarN | 0.00138 | 0.00184 | 0.00119 |
| 5 bits, plain | 0.00139 | 0.00198 | 0.00126 |
| 4 bits, KVarN | 0.00140 | 0.00193 | 0.00131 |
| 4 bits, plain | 0.00141 | 0.00245 | 0.00141 |
| 2 bits, plain | 0.00213 (2 texts) | 0.08249 | 0.05185 |

"Plain" mixes the 128 values of a token with a Hadamard rotation, then rounds them with one scale per token. KVarN also balances the values across groups of 128 tokens, which is worth about one bit on long texts. The engine has the 8-bit and the 5-bit KVarN index; I only simulated the others.

### The 5-bit search index

`--kv-idx kvarn5` frees 1.18 GiB across the two cards at the same speed. Both columns ran on 2x RTX 2080 Ti with Gyro-M-Fast:

| Speeds in tokens/s | `--kv-idx q8` | `--kv-idx kvarn5` |
|---|---:|---:|
| Index for 8 chats of 400,000 tokens | 3.24 GiB | 2.06 GiB |
| Writing, 1 chat, after a 154,076-token text | 79.3 | 81.0 |
| Writing, 1 short chat, code | 91.5 | 91.5 |
| Writing, 8 short chats together, code | 289.5 | 291.2 |
| Writing, 8 short chats together, prose | 287.8 | 290.4 |
| KL divergence, novel, 153,600 tokens | 0.00174 | 0.00179 |
| KL divergence, Python code, 153,600 tokens | 0.00110 | 0.00115 |
| KL divergence, novel, 8,192 tokens | 0.00292 | 0.00301 |
| KL divergence, Python code, 8,192 tokens | 0.00066 | 0.00073 |
| Reading, 8 chats of 116,000 tokens each at once | 310 s | 310 s |
| Writing, 8 chats together, after those texts | 314 | 323 |

The last two rows are from the current version, with three starts per setting; the other speeds are from 23 December.

## Known issues

- Builds from before the evening of 23 December have a bug with `--kv kvarn65`: after a full reset, a chat continued from a saved point could read overwritten cache rows, and the answer drifted slightly. Pull and rebuild.
- The log sometimes prints a nonsense speed such as `3000000000.00 tok/s`. Ignore it.

## Credits

[Strata](https://github.com/Niko1221/Strata) and its NemoChonk engine are by Niko1221 and contributors ([MIT license](LICENSE)); please [support the original project](https://github.com/sponsors/Niko1221). The Gyro files are by [agentionai](https://huggingface.co/agentionai). An AI model (Gemini 4 Neon) wrote most of the new code and separate model runs reviewed it; I built and tested it on the hardware above with Claude Code. The `kvarn` cache formats come from BeeLlama (MIT, see engine/src/nemochonk/NOTICE.md).
