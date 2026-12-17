# S03 Second-Cycle Encoders Track: Verified Peer-Reviewed Primary Sources

- **Track**: `s03_encoders` (`research/s03-encoders`)
- **Author**: `encoders-bela`
- **Verification**: All 12 primary peer-reviewed papers verified against published proceedings / ACL Anthology / NeurIPS / IJCAI / ACM Digital Library / arXiv records prior to preregistration freeze.
- **Deduplication guarantee**: Every mechanism is an isolated, distinct neural relational text representation architecture from a distinct primary paper, with zero overlap against S03 Cycle-1 state/runtime/validation/robust tracks or S03 Cycle-2 routing/reserve/scope tracks.

---

## 1. ENC01 — Decomposable Attention (Attend–Compare–Aggregate)
- **Primary Paper**: Ankur P. Parikh, Oscar Täckström, Dipanjan Das, and Jakob Uszkoreit (2016). *A Decomposable Attention Model for Natural Language Inference*. Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (**EMNLP 2016**), pp. 2249–2255. arXiv:1606.01933.
- **Core Mechanism**: Three order-independent stages over token representations $A = (a_1, \dots, a_{L_q})$ and $B = (b_1, \dots, b_{L_r})$:
  1. **Attend**: Unnormalized cross-attention $e_{ij} = F(a_i)^\top F(b_j)$ with shared feedforward network $F$; soft alignments $\beta_i = \sum_j \text{softmax}_j(e_{ij}) b_j$ and $\alpha_j = \sum_i \text{softmax}_i(e_{ij}) a_i$.
  2. **Compare**: Independent local comparison $v_{1,i} = G([a_i; \beta_i])$, $v_{2,j} = G([b_j; \alpha_j])$.
  3. **Aggregate**: Sum pooling $v_1 = \sum_i v_{1,i}$, $v_2 = \sum_j v_{2,j}$, followed by classifier $H([v_1; v_2])$.
- **Adaptation Fidelity & Limitations**: Faithful to Eqs. 1–6 (without optional intra-sentence attention, isolating pure order-free decomposable alignment). Miniaturized to $d=32$, hidden $h=32$, learned from scratch on `sgd_fit` (`V=2,755`) instead of 300d frozen GloVe. Limitation: pure order-free alignment cannot distinguish word-order reversals without intra-sentence positional terms, and OOV unseen-domain nouns map to `<UNK>`.

## 2. ENC02 — ESIM (Enhanced Sequential Inference Model)
- **Primary Paper**: Qian Chen, Xiaodan Zhu, Zhen-Hua Ling, Si Wei, Hui Jiang, and Diana Inkpen (2017). *Enhanced LSTM for Natural Language Inference*. Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (**ACL 2017**), Vol. 1, pp. 1657–1668. arXiv:1609.06038.
- **Core Mechanism**: Sequential chain-LSTM inference pipeline:
  1. **Input Encoding**: Shared BiLSTM over question $Q$ and reply $R$ yielding contextual states $\bar{a}_i, \bar{b}_j$.
  2. **Local Inference Modeling**: Dot-product alignment $e_{ij} = \bar{a}_i^\top \bar{b}_j \to \tilde{a}_i, \tilde{b}_j$, enhanced via heuristic difference and Hadamard product $m_a = [\bar{a}; \tilde{a}; \bar{a}-\tilde{a}; \bar{a}\odot\tilde{a}]$, $m_b = [\bar{b}; \tilde{b}; \bar{b}-\tilde{b}; \bar{b}\odot\tilde{b}]$.
  3. **Inference Composition**: Projection + ReLU into a second BiLSTM yielding $v_a, v_b$, aggregated by concatenated mean + max pooling $[v_{a,\text{avg}}; v_{a,\text{max}}; v_{b,\text{avg}}; v_{b,\text{max}}] \to \text{MLP}$.
- **Adaptation Fidelity & Limitations**: Faithful to sequential ESIM (Section 3.1–3.3; excludes syntactic Tree-LSTM extension). Miniaturized to $d=32$, BiLSTM hidden size $16$ per direction ($32$ total). Limitation: sequential BiLSTM parameters have higher variance under small-sample (`N=2,436`) regime and OOV domain nouns collapse to `<UNK>`.

## 3. ENC03 — BiMPM (Bilateral Multi-Perspective Matching)
- **Primary Paper**: Zhiguo Wang, Wael Hamza, and Radu Florian (2017). *Bilateral Multi-Perspective Matching for Natural Language Sentences*. Proceedings of the 26th International Joint Conference on Artificial Intelligence (**IJCAI 2017**), pp. 4144–4150. arXiv:1702.03814.
- **Core Mechanism**: Matching–aggregation architecture with bilateral ($Q \to R$ and $R \to Q$) multi-perspective cosine matching $f_m(v_1, v_2; W) = [\cos(W_k \odot v_1, W_k \odot v_2)]_{k=1}^l$:
  1. **Context Representation**: Shared BiLSTM over $Q$ and $R$ yielding directional states $\vec{h}, \overleftarrow{h}$.
  2. **Multi-Perspective Matching Layer**: Applies all four paper strategies in both directions for forward and backward states: (i) Full-Matching against final state, (ii) Maxpooling-Matching across all steps, (iii) Attentive-Matching against cosine-weighted mean, (iv) Max-Attentive-Matching against highest-cosine step.
  3. **Aggregation Layer**: Second BiLSTM over matching sequences, concatenating final directional hidden states $\to$ MLP.
- **Adaptation Fidelity & Limitations**: Faithful to all 4 bilateral matching strategies (Section 3.3) with $l=8$ perspectives and hidden size $16$ per direction; omits character-LSTM input concatenation (word embeddings only to maintain vocabulary parity across neural encoders).

## 4. ENC04 — ARC-II (Early 2D Interaction Grid Convolution)
- **Primary Paper**: Baotian Hu, Zhengdong Lu, Hang Li, and Qingcai Chen (2014). *Convolutional Neural Network Architectures for Matching Natural Language Sentences*. Advances in Neural Information Processing Systems 27 (**NeurIPS 2014**), pp. 2042–2050. arXiv:1503.03244.
- **Core Mechanism**: Interaction-centric 2D convolutional network (Section 3.2):
  1. **Layer 1 (1D phrase-pair interaction)**: For every position pair $(i, j)$ across $Q \times R$, concatenates local $k_1$-word windows $[e^q_{i:i+k_1}; e^r_{j:j+k_1}]$ and applies a shared linear filter + ReLU to construct an early 2D multi-channel interaction grid $Z^{(1)} \in \mathbb{R}^{C_1 \times L_q \times L_r}$.
  2. **Hierarchical 2D Conv + Pooling**: Alternating 2D max-pooling (`2x2`) and 2D convolution (`3x3`, $C_2$ channels) followed by adaptive 2D max-pooling (`4x4`) and MLP classification.
- **Adaptation Fidelity & Limitations**: Faithful to ARC-II's early phrase-window interaction grid (rather than post-hoc cosine similarity grids), miniaturized to $k_1=3$, $C_1=16, C_2=24$, fixed sequence window $(L_q=48, L_r=32)$. Limitation: fixed 2D pooling grid loses exact absolute position beyond local window hierarchies.

## 5. ENC05 — DCNN (Dynamic $k$-Max Pooling Convolutional Network)
- **Primary Paper**: Nal Kalchbrenner, Edward Grefenstette, and Phil Blunsom (2014). *A Convolutional Neural Network for Modelling Sentences*. Proceedings of the 52nd Annual Meeting of the Association for Computational Linguistics (**ACL 2014**), Vol. 1, pp. 655–665. arXiv:1404.2188.
- **Core Mechanism**: Cascaded wide 1D convolutions + folding + order-preserving dynamic $k$-max pooling:
  1. **Wide 1D Convolution**: Pads sequence boundaries by $m-1$ so every edge token participates fully in every filter position.
  2. **Dynamic $k$-Max Pooling**: Selects the $k_l = \max(k_{\text{top}}, \lceil \frac{L - l}{L} s \rceil)$ highest activations per row **preserving their left-to-right relative order**.
  3. **Folding**: Sums adjacent pairs of feature rows element-wise between layers to induce cross-dimension dependencies without extra parameters.
- **Adaptation Fidelity & Limitations**: Faithful to wide 1D conv + folding + order-preserving dynamic $k$-max pooling (`L=2` conv layers, $k_{\text{top}}=4$, filter widths $m_1=5, m_2=3$). Extended from single-sentence classification to relational `(Q, R)` admissibility via Siamese encoding of `Q` and `R` plus `[h_q; h_r; |h_q - h_r|; h_q * h_r]` readout (explicitly noted as a Siamese pair adaptation).

## 6. ENC06 — TextCNN (Multi-Width Max-Over-Time CNN)
- **Primary Paper**: Yoon Kim (2014). *Convolutional Neural Networks for Sentence Classification*. Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (**EMNLP 2014**), pp. 1746–1751. arXiv:1408.5882.
- **Core Mechanism**: Single-layer parallel 1D convolutions spanning full embedding width $d$ with multiple n-gram filter heights $h \in \{2, 3, 4\}$ (`F=16` filters per width) followed by **global max-over-time pooling** (retaining only the single maximum activation per filter across the entire sequence), dropout, and linear readout.
- **Adaptation Fidelity & Limitations**: Faithful to `CNN-rand` (end-to-end learned word embeddings from scratch on `sgd_fit`, no static Word2Vec channel). Extended from single-sentence to relational `(Q, R)` via shared Siamese TextCNN over `Q` and `R` with `[h_q; h_r; |h_q - h_r|; h_q * h_r]` readout. Key contrast with ENC05 (DCNN): max-over-time retains only 1 peak per filter and discards inter-phrase relative order.

## 7. ENC07 — Skip-Connection Deep Averaging Network (Skip-DAN)
- **Primary Paper**: Mohit Iyyer, Varun Manjunatha, Jordan Boyd-Graber, and Hal Daumé III (2015). *Deep Unordered Composition Rivals Syntactic Methods for Text Classification*. Proceedings of the 53rd Annual Meeting of the Association for Computational Linguistics (**ACL 2015**), Vol. 1, pp. 1681–1691.
- **Core Mechanism**: Unordered neural composition with **word dropout** ($p=0.2$, stochastically dropping whole token occurrences before averaging during training) + mean pooling of surviving word embeddings $\bar{v}_q, \bar{v}_r$ + deep feedforward composition layers.
- **Adaptation Fidelity & Limitations**: Explicitly documents two adaptations beyond vanilla Iyyer 2015: (i) relational pair input $[v_q; v_r; |v_q - v_r|; v_q \odot v_r]$ projected to hidden dim $H=64$; (ii) **residual skip connections** across the two hidden MLP layers ($h^{(l+1)} = \text{ReLU}(W^{(l)} h^{(l)} + b^{(l)}) + h^{(l)}$) so linear averaged-embedding signals pass directly to the readout alongside nonlinear feature combinations. Strictly unordered (no convolutions, no recurrence, no attention).

## 8. ENC08 — fastText (Low-Rank Word N-Gram Averaging)
- **Primary Paper**: Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov (2017). *Bag of Tricks for Efficient Text Classification*. Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics (**EACL 2017**), Vol. 2, pp. 427–431. arXiv:1607.01759.
- **Core Mechanism**: Linear low-rank bottleneck classifier $\hat{y} = B (A \bar{x}) + b$ where $\bar{x}$ is the averaged bag of word unigrams + **hashed word bigrams and trigrams** (deterministic hash into fixed bucket table $V_{\text{hash}} = 4{,}096$) projected through a rank-$d=32$ embedding matrix $A$ with **zero hidden nonlinearity**.
- **Adaptation Fidelity & Limitations**: Faithful to Joulin 2017 Eq. 1 (flat binary sigmoid instead of Huffman hierarchical softmax because $C=2$). Relational `(Q, R)` input is represented via role-prefixed word 1–3-grams (`q:...`, `r:...`) in a single hashed bag so bigrams/trigrams capture local phrase order (e.g., `"no changes"`, `"make it"`, `"don't change"`) without deep layers. Limitation: lacks explicit cross-sentence token alignment (`Q` vs `R` slot identity).

## 9. ENC09 — DRMM (Deep Relevance Matching Model — Histogram Match Kernel)
- **Primary Paper**: Jiafeng Guo, Yixing Fan, Qingyao Ai, and W. Bruce Croft (2016). *A Deep Relevance Matching Model for Ad-hoc Retrieval*. Proceedings of the 25th ACM International on Conference on Information and Knowledge Management (**CIKM 2016**), pp. 55–64. arXiv:1711.08611.
- **Core Mechanism**: Query-term-level interaction histogram model with term-importance gating:
  1. Computes pairwise cosine similarity between each query term and every document term using **fixed** word embeddings (here: deterministic 32d PPMI-SVD embeddings fit strictly on `sgd_fit`, zero external corpora), with exact string identity mapped to the dedicated exact-match bin `[1.0]` (including OOV tokens!).
  2. Converts each query term's similarity row into an 11-bin **Log-Count Histogram (LCH)** ($\log(1 + c_b)$ across 10 uniform bins in $[-1, 1)$ plus 1 exact-match bin).
  3. Passes each term histogram through a shared 2-layer feedforward network to produce scalar term match score $z_i$, aggregated via **Term-Vector + IDF softmax gating** $g_i = \text{softmax}_i(w_g^\top e_i + \beta \cdot \text{idf}_i)$.
- **Adaptation Fidelity & Limitations**: Faithful to `DRMM_LCH` (Guo 2016 Section 3.2). Task role mapping: the short **user reply** $R$ (avg 7.1 words) serves as the query probing the longer **assistant confirmation question** $Q$ (avg 19.7 words, the document), so every reply discourse/slot token receives its own histogram and term gate. Limitation: hard histogram binning is non-differentiable w.r.t. embeddings, preventing end-to-end embedding adaptation.

## 10. ENC10 — K-NRM (Differentiable Gaussian Kernel Pooling)
- **Primary Paper**: Chenyan Xiong, Zhuyun Dai, Jamie Callan, Zhiyuan Liu, and Russell Power (2017). *End-to-End Neural Ad-hoc Ranking with Kernel Pooling*. Proceedings of the 40th International ACM SIGIR Conference on Research and Development in Information Retrieval (**SIGIR 2017**), pp. 55–64. arXiv:1706.06613.
- **Core Mechanism**: End-to-end differentiable soft-match kernel pooling over the word-level translation matrix $M_{ij} = \cos(e_{r_i}, e_{q_j})$ (with exact OOV string match pinned to $1.0$):
  1. Applies $K=11$ RBF Gaussian kernels $K_k(M_{ij}) = \exp\big(-\frac{(M_{ij} - \mu_k)^2}{2\sigma_k^2}\big)$: 1 exact-match kernel ($\mu_0=1.0, \sigma_0=10^{-3}$) + 10 soft kernels ($\mu_k \in \{-0.9, -0.7, \dots, +0.9\}, \sigma_k=0.1$).
  2. Aggregates per-kernel log-sum soft-TF across reply terms: $\phi_k(M) = \sum_{i=1}^{L_r} \log\big(\epsilon + \sum_{j=1}^{L_q} K_k(M_{ij})\big)$.
  3. Scores via linear LeToR layer $w^\top \phi(M) + b$, **backpropagating gradients into the word embeddings** (initialized from the exact same `sgd_fit`-only PPMI-SVD space as DRMM).
- **Adaptation Fidelity & Limitations**: Faithful to Xiong 2017 Section 3 (uses balanced binary cross-entropy instead of pairwise hinge ranking loss to stay strictly loss-matched with all other encoders). Directly tests Xiong 2017's thesis against DRMM (ENC09): whether differentiable soft-match embedding tuning beats static histograms.

## 11. ENC11 — DUET (Dual Local Exact + Distributed Representation, with Ablations)
- **Primary Paper**: Bhaskar Mitra, Fernando Diaz, and Nick Craswell (2017). *Learning to Match using Local and Distributed Representations of Text for Web Search*. Proceedings of the 26th International Conference on World Wide Web (**WWW 2017**), pp. 1291–1299. arXiv:1610.08136.
- **Core Mechanism**: Jointly trained two-tower model summing a local exact-match score and a distributed semantic score ($s(Q, R) = s_L(Q, R) + s_D(Q, R)$):
  1. **Local Model (`ENC11a_duet_local`)**: Constructs exact binary token-match matrix $X_L \in \{0,1\}^{L_q \times L_r}$ directly from normalized raw tokens (works natively on OOV domain entities!), applies 1D convolution across the query axis (spanning all $L_r$ reply positions), tanh, and dense readout to produce $s_L$.
  2. **Distributed Model (`ENC11b_duet_dist`)**: Encodes every token as a hashed character-trigram ($n$-graph, $G=512$ buckets) bag vector (Mitra 2017 Section 3.2), applies separate Conv1D + pooling over $Q$ and $R$, element-wise Hadamard interaction $h_q \odot H_r$, and dense readout to produce $s_D$.
  3. **Joint DUET (`ENC11_duet_joint`)**: Sums $s_L + s_D$ trained end-to-end.
- **Adaptation Fidelity & Limitations**: Faithful to Mitra 2017 Fig. 2 & Eqs. 1–3, miniaturized to $G=512$ char-trigram buckets and $H=32$ hidden channels. All three variants (`ENC11_duet_joint`, `ENC11a_duet_local`, `ENC11b_duet_dist`) are trained and evaluated independently as explicit ablations.

## 12. ENC12 — SMN (Sequential Matching Network — Hierarchical Utterance-Turn GRU)
- **Primary Paper**: Yu Wu, Wei Wu, Chen Xing, Ming Zhou, and Zhoujun Li (2017). *Sequential Matching Network: A New Architecture for Multi-turn Response Selection in Retrieval-Based Chatbots*. Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (**ACL 2017**), Vol. 1, pp. 496–505. arXiv:1612.01627.
- **Core Mechanism**: Hierarchical multi-turn utterance-response matching architecture:
  1. Takes the last $T=6$ dialogue context utterances $(u_1, \dots, u_T)$ preceding the user reply $r$ (rather than only the immediately preceding question $Q$).
  2. **Utterance-Response Matching**: For each turn $u_t$, builds a 2-channel interaction image $[M_{1,t}, M_{2,t}]$ combining word-embedding similarity $M_{1,t} = E(u_t) E(r)^\top$ and GRU segment-level bilinear similarity $M_{2,t} = H_{u_t} A H_r^\top$, then applies shared 2D Conv (`3x3`) + 2D MaxPool + linear projection to extract turn matching vector $v_t$.
  3. **Matching Accumulation**: Feeds $(v_1, \dots, v_T)$ chronologically through a turn-level GRU (`GRU_turn`) to model multi-turn slot carryover and topic shifts, predicting admissibility from the final accumulated state $h_T$.
- **Adaptation Fidelity & Limitations**: Faithful to Wu 2017 Section 3 (both word-level and GRU-segment interaction channels + 2D CNN + turn-level GRU accumulation), miniaturized to $T=6$ turns, $L_u=32$, $d=32$, GRU hidden $16$. On 2-turn synthetic suites (`S02` pairs, `mixture_control_v1`) where only $T \in \{1,2\}$ prior turns exist, earlier turn slots are masked cleanly; on multi-turn `SGD` (avg 14.3 turns) and `Taskmaster-3` (avg 16.6 turns), SMN directly exploits multi-turn context unavailable to single-pair `(Q, R)` models.
