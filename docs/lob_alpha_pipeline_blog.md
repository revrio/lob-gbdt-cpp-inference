# Predicting Short-Term Mid-Price Movements: From Order Book Microstructure to Low-Latency C++ Inference

Every time a trader places, cancels, or fills an order, the shape of the limit order book shifts slightly. In this project, we wanted to see whether those short-lived shifts in supply and demand carry enough signal to predict the next move in Bitcoin's mid-price over a horizon of roughly five seconds.

To test that idea end to end, we recorded live `BTCUSDT` order book snapshots from Binance, engineered eleven microstructure features from each incoming snapshot and its recent history, and trained a three-class LightGBM model in Python to classify upcoming price moves as `Down`, `Flat`, or `Up`. Once the model and feature definitions were frozen into a strict specification, we built a C++ inference engine that reproduces those exact calculations and tree evaluations one update at a time as snapshots stream in.

Because the Python pipeline defines the rules that C++ has to match bit for bit, we start with the data, the prediction target, and the feature set. From there, we trace a single real snapshot step by step through the feature buffers and decision trees, and finish with what we measured when replaying the full multi-million-row dataset in C++.

## What the model predicts

A limit order book is the live ledger of resting orders waiting to trade at different prices. A bid is an order to buy, and an ask is an order to sell. The book lists bids from highest price down and asks from lowest price up, showing the total quantity waiting at each level. Rather than tracking every individual order event on the exchange, our pipeline works on order book snapshots: point-in-time pictures of the top ten bid levels and top ten ask levels (40 price and size values in total), paired with a receive timestamp and the exchange's update sequence ID.

$$
\begin{gathered}
P_1^B(t) > P_2^B(t) > \cdots > P_{10}^B(t) \\
P_1^A(t) < P_2^A(t) < \cdots < P_{10}^A(t) \\
q_i^B(t), \quad q_i^A(t), \qquad i = 1, \ldots, 10
\end{gathered}
$$

Our target is based on the mid-price, which sits halfway between the best bid and the best ask. In the equation below, $B$ denotes the bid side, $A$ denotes the ask side, and the subscript $1$ picks the best price on each side.

$$P_{\mathrm{mid}}(t) = \frac{P_1^B(t) + P_1^A(t)}{2}$$

The model predicts how the mid-price will move over the next 50 updates. Because Binance pushes snapshots nominally every 100 ms, 50 updates correspond to roughly five seconds, though the exact wall-clock interval varies slightly depending on when messages arrive.

$$\Delta P_{50}(t) = P_{\mathrm{mid}}(t + 50) - P_{\mathrm{mid}}(t)$$

$$
y(t) = \begin{cases}
0\ (\mathrm{Down}), & \Delta P_{50}(t) < -\theta \\
1\ (\mathrm{Flat}), & -\theta \le \Delta P_{50}(t) \le \theta \\
2\ (\mathrm{Up}), & \Delta P_{50}(t) > \theta
\end{cases}
$$

We set the threshold to $\theta = \$0.50$ so small, noisy fluctuations count as `Flat`; a move of exactly 50 cents in either direction still falls in that class. Moves strictly larger than $\$0.50$ downward or upward are labeled `Down` or `Up`.

## Recording and preparing the book

The dataset contains 3,855,454 `BTCUSDT` snapshots recorded live from the Binance Spot WebSocket partial-depth stream (`@depth10@100ms`). On each 100 ms tick, Binance sends the latest ten bid levels and ten ask levels along with a monotonic `lastUpdateId`; our recorder attaches the local arrival timestamp in milliseconds and writes the stream out in batches. Across the recording, the bid-ask spread was locked at one cent in 99.95% of snapshots, with a median of $\$0.01$. Because the spread itself rarely widens, short-term buying and selling pressure shows up first in the queue sizes at those price levels, making order-book depth a far better place to look for signals.

Before computing features, we verified that the recording had no missing or nonpositive prices or sizes, no crossed books, and no price levels out of order. We also froze the exact list of input files so Python training and C++ replay always start from the same data.

Live WebSocket messages do not always arrive like clockwork. Network jitter, quiet intervals, or reconnects between recording sessions all create delays. A brief pause is harmless, but computing rolling features across a long break would blend stale history with a changed market. We kept consecutive snapshots in the same segment whenever the gap between them was at most 1 second (1,000 ms), and started a fresh segment for anything longer.

$$\Delta T_t = \mathrm{timestamp}_{\mathrm{ms}}(t) - \mathrm{timestamp}_{\mathrm{ms}}(t - 1) \le 1000\,\mathrm{ms}$$

That rule partitioned the recording into 3,201 segments. At the start of each segment, the first 300 updates (roughly 30 seconds) fill the rolling feature windows before any prediction is made. When building the training dataset, we also left out the final 50 updates of each segment because their future mid-price lies outside the segment. After those trims, we were left with 3,363,397 labeled rows to split chronologically by date.

### What the current snapshot tells the model

Each incoming snapshot yields eleven features in total: six calculated strictly from the current snapshot, and five that track recent updates over rolling windows. All ratio features include a small $\varepsilon = 10^{-9}$ guard in the denominator so an empty level never causes division by zero. The first two single-snapshot features look at the touch: `spread` measures the dollar gap between the best ask and best bid (which stays at $\$0.01$ almost all the time, so widening signals a brief liquidity vacuum), while `micro_minus_mid` subtracts the mid-price from the micro-price. Because the micro-price weights each best price by the queue size on the opposite side, a heavy bid queue pulls it toward the ask, capturing upward pressure before the mid-price even ticks up.

$$P_{\text{micro}}(t) = \frac{P_1^B(t)\, q_1^A(t) + P_1^A(t)\, q_1^B(t)}{q_1^B(t) + q_1^A(t) + \varepsilon}$$

$$\text{micro\_minus\_mid}(t) = P_{\text{micro}}(t) - P_{\text{mid}}(t)$$

The remaining four single-snapshot features capture depth and ladder shape across the top ten levels. Three zoned queue imbalances (`imb_l1`, `imb_l2_3`, and `imb_l4_10`) compute normalized bid-minus-ask volume ratios bounded between $-1$ and $+1$ at Level 1 (the touch), Levels 2–3 (the queue immediately behind it), and Levels 4–10 (deeper resting support and resistance). The fourth feature, `span_asym`, compares how much price distance the ten levels cover on the ask side versus the bid side. A wider dollar span on one side means fewer orders are packed per dollar, making it easier for price to move through that side of the book.

Beyond the current snapshot, five rolling features summarize what just happened leading up to it. Three of them (`ofi_10`, `ofi_50`, and `ofi_300`) sum one-update Order Flow Imbalance (OFI) over the last 10, 50, and 300 updates (roughly 1, 5, and 30 seconds). Each single-tick OFI event compares how much buying versus selling pressure arrived at the top of the book between consecutive snapshots, crediting new size when a best price improves, net queue changes when price holds steady, and lost size when a level retreats. The final two features look at recent price action over 50 updates: `ret_50` measures the net mid-price change (short-term momentum), while `vol_50` measures the rolling population standard deviation of one-update mid-price changes (how choppy or quiet the market has been). We wrote down the exact formulas and feature order in [feature_spec.md](../contract/feature_spec.md).

## Why we split depth into zones

On average across the recording, Level 1 alone held 82.52% of top-ten bid quantity and 78.81% of top-ten ask quantity. We calculated those shares for each snapshot and averaged them over the full dataset. With that much volume concentrated right at the best prices, cumulative depth features would mostly end up recounting the same Level 1 queues.

![Average share of top-ten quantity by level and side](plots/liquidity_concentration.png)

*Figure 1. Average share of top-ten quantity by level and side.*

To avoid that overlap, we grouped the book into Level 1, Levels 2–3, and Levels 4–10 so each imbalance feature could describe a distinct layer of the book. Level 1 had a correlation of 0.998 with cumulative Levels 1–3, which dropped to 0.625 when we compared it with Levels 2–3 on their own.

![Correlations across 3,363,397 modeling rows](plots/imbalance_correlation_comparison.png)

*Figure 2. Correlations across 3,363,397 modeling rows.*

## Training and choosing the decision rule

We kept the train, validation, and test split in strict chronological order: training ran through 3 November (2,101,898 rows), validation covered 4 November (450,212 rows), and testing began on 5 November (811,231 rows), all aligned to IST in 2026. To prevent look-ahead leakage across split boundaries, we dropped targets that reached into the next split and skipped the first 100 raw updates of both the validation and test periods.

We trained a three-class LightGBM model with a maximum tree depth of 5 and a learning rate of 0.05. Validation log loss reached its minimum at round 183; because each boosting round adds one tree per class, the saved model contains 549 trees.

Because roughly half the dataset falls in the `Flat` class, a baseline that always predicts `Flat` scores 50.92% test accuracy while missing every upward or downward move. Macro-F1 gives all three classes equal weight, making it a much better metric for evaluating directional skill.

$$\mathrm{Macro\text{-}F1} = \frac{\mathrm{F1}_{\mathrm{Down}} + \mathrm{F1}_{\mathrm{Flat}} + \mathrm{F1}_{\mathrm{Up}}}{3}$$

The standard rule picks whichever class has the highest probability. Under our conviction threshold rule, `Up` or `Down` only triggers when its probability clears $\tau$ and exceeds the opposite direction's probability; every other case comes out as `Flat`.

$$
\hat{y}(t) = \begin{cases}
2\ (\mathrm{Up}), & p_U(t) > \tau \ \mathrm{and} \ p_U(t) > p_D(t) \\
0\ (\mathrm{Down}), & p_D(t) > \tau \ \mathrm{and} \ p_D(t) > p_U(t) \\
1\ (\mathrm{Flat}), & \mathrm{otherwise}
\end{cases}
$$

We swept thresholds from 0.20 to 0.45 on the validation data. At $\tau = 0.31$, Macro-F1 peaked at 0.5389, so we locked that threshold in for the test set.

![Validation threshold sweep](plots/conviction_tuning_curve.png)

*Figure 3. The threshold sweep uses validation data.*

## What the test period showed

| Model | Test accuracy | Test Macro-F1 |
| :--- | ---: | ---: |
| Always Flat | 50.92% | 0.2249 |
| Level-1 imbalance rule | 52.83% | 0.4970 |
| Logistic regression, default | 61.10% | 0.5066 |
| Logistic regression, tuned ($\tau = 0.33$) | 61.50% | 0.5709 |
| LightGBM, default | 63.28% | 0.5539 |
| LightGBM, tuned ($\tau = 0.31$) | 62.02% | 0.5848 |

With the threshold, LightGBM's test Macro-F1 went from 0.5539 to 0.5848. It caught 51.68% of `Up` moves, up from 37.67%, while accuracy fell from 63.28% to 62.02%. Tuned logistic regression reached 0.5709 Macro-F1. The imbalance rule used a cutoff of 0.75 picked on validation data.

Micro-price minus mid-price, recent volatility, and Level-1 imbalance accounted for roughly 72% of the total split gain combined, making them the signals the fitted trees relied on most.

![Share of total split gain by feature in the saved model](plots/feature_importance_gain.png)

*Figure 4. Share of total split gain by feature in the saved model.*

Tuned LightGBM called a direction 417,600 times on the test set. We treated each call as a signed 1 BTC position, scored it against the next price move, and took off half the current spread. The cumulative total was roughly 6% higher than tuned logistic regression. The windows overlap and the calculation leaves out fees, fills, and position limits, so the total is useful for comparing the signals on equal terms.

## C++ inference starts with the model contract

Each split in the saved LightGBM model references a feature purely by its numeric index. If feature 1 and feature 9 are swapped, or if C++ computes a feature slightly differently from Python, the model will still load without errors and silently produce wrong predictions. To prevent that drift, we exported the trained model, the exact feature formulas, the runtime settings, and a reference set of snapshots along with their Python outputs. Together, those files form a shared contract that lets us run the same model in C++ and verify exact numerical agreement.

| File | What it gives the C++ side |
| :--- | :--- |
| `model.txt` | The 549 learned trees and their feature names |
| `feature_spec.md` | Feature order, formulas, and history rules |
| `metadata.json` | Class order, gap cutoff, warm-up, and $\tau = 0.31$ |
| Example input and output CSVs | Snapshots and expected Python features, raw scores, probabilities, and classes |

Before a row reaches the feature engine, the [CSV reader](../cpp/src/csv_reader.cpp) validates the header and column count, strictly increasing row and update IDs, nondecreasing timestamps, positive finite prices and sizes, and a properly ordered book where the best bid sits below the best ask.

Each validated snapshot goes into the feature engine first. Once the warm-up window is filled and all eleven features are ready, the saved trees evaluate them to produce a prediction. The model itself loads once up front, before the replay loop begins:

```cpp
const auto model = lob::LightGBMModel::load("contract/model.txt");
lob::FeatureEngine engine;
lob::FeatureVector features{};

// For each validated snapshot in order:
if (engine.update(snapshot, features)) {
    const auto result = model.predict(features, 0.31);
    // result contains raw scores, probabilities, and class_id.
}
```

We saved the tuned threshold in `metadata.json`. On each ready snapshot, `model.predict` computes three class probabilities and applies that threshold to decide which class the engine returns.

## Keeping just enough recent history

The feature engine consumes one snapshot at a time and stores its rolling history in [circular buffers](../cpp/include/lob/ring_buffer.hpp). Each buffer has a fixed capacity and wraps back to the beginning once full, overwriting the oldest entry in place so normal updates never shift elements or allocate memory.

| Feature group | State needed for the next update |
| :--- | :--- |
| Spread, micro-price, depth zones, span | The current snapshot |
| OFI over 10, 50, and 300 updates | Previous best prices and quantities, plus a ring and running sum for each window |
| 50-update mid-price change | 51 mid-prices, including both endpoints |
| 50-update volatility | 50 one-update price changes and a rolling variance |

Each OFI feature maintains a rolling sum of the latest $w$ one-update events $e$, where $w$ is the window size in updates.

$$\mathrm{OFI}_w(t) = \sum_{k=0}^{w-1} e_{t-k}, \qquad w \in \{10, 50, 300\}$$

### The first ready row

Rows in the sample fixture are zero-indexed: rows 0–299 warm up the buffers, and row 300 is the first to emit a prediction. Between row 299 and row 300, the best bid and best ask prices stayed fixed at $\$76,756.00$ and $\$76,756.01$. The best bid size held steady at 4.15774 BTC, while the best ask size ticked up slightly from 0.36962 to 0.36969 BTC.

When both best prices hold steady, the one-update OFI is simply the change in bid size minus the change in ask size, giving $-0.00007$ BTC on this step. The engine adds that event to all three rolling windows while evicting the oldest entry from any window that is already full. At row 300, the 10-update OFI sum stands at roughly 0.13953 BTC, and that updated sum is what enters the trees.

### What a gap does

If more than 1,000 ms passes between consecutive snapshots, the engine clears its buffers and treats the incoming snapshot as the start of a new segment. Up to 1,000 ms, it keeps its history; at 1,001 ms, it resets. On the first row of a new segment, the one-update OFI event is zero because there is no prior quote to compare against. Once a segment finishes warming up, however, the engine predicts right through its final snapshot because inference depends only on past and current data.

## From a feature vector to a prediction

When the [model loader](../cpp/src/model.cpp) starts up, it checks that the feature ordering matches the contract and validates every tree's structure, including split feature indices, child references, and finite thresholds. In the exported format, a child index of zero or more points to another split node, while a negative index selects a leaf. Starting at the root, the evaluator follows the left branch whenever a feature value is less than or equal to the threshold.

Below is the path row 300 takes through the first `Down` tree (the values in the table are rounded for readability, while C++ compares full double-precision floats).

| Node | Feature | Row value | Threshold | Branch |
| :--- | :--- | ---: | ---: | :--- |
| 0 | `micro_minus_mid` | 0.004166 | $-0.003934$ | Right |
| 2 | `ret_50` | 0.000000 | $-0.010000$ | Right |
| 3 | `micro_minus_mid` | 0.004166 | $-0.000711$ | Right |
| 5 | `ret_50` | 0.000000 | 11.995000 | Left |
| 9 | `ofi_10` | 0.139530 | $-0.537420$ | Right |

The path ends at leaf 10 and adds roughly $-1.52346$ to the `Down` score. Across the ensemble, the 549 trees alternate in `Down`, `Flat`, `Up` order, so each tree contributes its leaf value directly to its class's running total (with learning-rate shrinkage already baked into the exported leaves). Once all trees have been evaluated, softmax turns the three raw totals into probabilities, subtracting the largest score $m$ first to keep the exponentials numerically safe.

$$p_c = \frac{\exp(s_c - m)}{\sum_{j=0}^{2} \exp(s_j - m)}, \qquad m = \max_{0 \le j \le 2} s_j$$

| Class | Raw score | Probability |
| :--- | ---: | ---: |
| Down | $-2.99689$ | 4.08% |
| Flat | $-0.31322$ | 59.75% |
| Up | $-0.81507$ | 36.17% |

On this [real row](../contract/golden_predictions.csv), `Flat` has the highest individual probability, yet C++ returns `Up` because 36.17% clears the conviction threshold $\tau = 0.31$ and sits well above `Down`'s 4.08%.

## Getting Python and C++ to agree

To verify parity, we started with 5,000 snapshots from a single continuous segment. First, we checked that C++ began predicting on the exact same row as Python; emitting a prediction even one row early can look plausible at a glance while silently using the wrong history. Across all 4,700 ready rows, every one of the 11 features, three raw scores, and three probabilities had to stay within $10^{-6}$ of Python's output, and every predicted class ID had to match exactly.

We ran the [prediction comparison](../cpp/tests/test_feature_parity.cpp) in two stages: once using features precomputed by Python (which isolates the model parser and tree evaluator), and once using raw snapshots streamed through the C++ feature engine. If only the raw-snapshot run diverges, we know right away to look at the rolling history.

### Why matching the formula was only the start

Tiny rounding differences can pass the numerical checks and still send a row down a different branch. At a split threshold of 0.20, both 0.1999999 and 0.2000001 sit right next to the cutoff, yet they branch in opposite directions. The resulting difference in leaf scores can be far larger than the tiny rounding gap that caused it.

To match how `pandas` accumulates the rolling OFI sum, we split each update into separate compensated steps for subtracting the outgoing value and adding the incoming one, and return the constant value times the window size whenever every slot in the window is identical. For rolling volatility, we used a compensated running variance that falls back to recalculating over the full window whenever floating-point cancellation threatens precision.

### Checking beyond one clean segment

We also [compared against Python](replay-benchmarks.md#counts-and-correctness) across 168,887 snapshots drawn from 23 files spanning the recording sessions. Across all 117,836 ready rows, the raw scores, probabilities, and predicted classes matched Python completely. On the full dataset replay, we also checked reset and prediction counts independently and verified that all replay modes produced identical outputs.

## Watching the C++ engine replay the book

The replay tool can run unpaced at full speed to measure throughput, or follow the recorded timestamps so you can watch the book evolve in the terminal. In watch mode, the display shows the top ten price levels, mid-price, spread, warm-up progress, live class probabilities, and the active class decision under the configured threshold.

Each snapshot is scheduled against a steady-clock deadline so processing time never drifts into the next wait. By default, the player fast-forwards over multi-second pauses while still passing the original timestamps to the feature engine so gap resets trigger accurately. Even though the terminal display refreshes only periodically, the engine processes every single snapshot underneath.

```bash
cpp/build/lob_replay --input contract/golden_input_lob.csv \
  --tau 0.31 --watch --speed 10
```

![The final frame of the sample, captured at accelerated playback](plots/replay_watch_sample.png)

*Figure 5. The final frame of the sample, captured at accelerated playback.*

By the last frame, the engine had made 4,700 predictions from 5,000 input rows. The timing shown on screen reflects that final update.

## Timing the engine on preloaded snapshots

To isolate pure compute speed from disk I/O, we preloaded the same 5,000 snapshots into memory and benchmarked three paths: feature updates alone, tree inference from precomputed features, and both stages together (including storing each result). In every run, the first 300 rows warmed up the buffers before timing began.

For each mode, we ran two untimed passes to warm up the code and data, then timed 20 whole passes for throughput. We also ran five passes timing each update individually, which gave us 23,500 latency samples per mode. The 99th percentile is the time that 99% of those samples met or beat.

| Warm fixture, per ready update | Median | 95th percentile | 99th percentile |
| :--- | ---: | ---: | ---: |
| Features | 0.085 µs | 0.102 µs | 0.114 µs |
| Inference | 9.989 µs | 26.139 µs | 32.598 µs |
| **Features and inference** | **9.544 µs** | **24.757 µs** | **29.901 µs** |

We timed each mode separately in a normal laptop session without pinning the process to a core. Cache state, scheduling, and clock speed can change between runs, so we use the combined measurement for the whole engine. The timer itself took 23 ns at the median. That matters when you're measuring work this short.

The [combined test](replay-benchmarks.md#current-warm-in-memory-engine-measurement) shows how long the engine takes when the snapshots are already in memory. Reading the CSV, writing predictions, and receiving data over a network are outside that timing. We timed the replay separately to see how fast the recording could go through the command-line tool.

## Where the full replay spent its time

Running single-threaded on an Intel Core 5 210H, the CLI replay processed all 3,855,454 snapshots, emitting 3,399,590 predictions and spending 455,864 rows on segment warm-ups. We ran the benchmark both with CSV output enabled and with output turned off; both runs evaluated the full model, and disabling output simply avoided formatting predictions and writing them to disk.

| Offline replay mode | Wall time | Snapshots per second |
| :--- | ---: | ---: |
| Without prediction CSV | 71.88 s | 53,635 |
| With prediction CSV | 80.25 s | 48,043 |

We also ran the replay with output enabled and per-stage timers turned on. Out of the 79.74-second total, evaluating the 549 trees accounted for 57.04 seconds while updating the streaming features took just 0.42 seconds; parsing and validating the input, along with formatting and writing the output, made up most of the remainder.

![Stage timings from a profiled run over the full recording](plots/replay_stage_timings.png)

*Figure 6. Stage timings from a profiled run over the full recording.*

The [replay](replay-benchmarks.md) timing covers local work on recorded data, from reading and checking the CSV to calculating features, making predictions, and writing output when enabled. Model loading has its own timer. We left watch mode out of the throughput runs because it spends time waiting and drawing the terminal display.

Our favorite part of the project is that we can follow one row from the order book to a prediction and see exactly how the engine got there. The saved Python outputs let us check each step, and the replay shows where the engine spends its time.
