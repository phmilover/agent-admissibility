# S03 Second-Cycle Encoders Track: Outcomes Ledger

- **Branch / Worktree**: `research/s03-encoders` (`/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-encoders-20261202`)
- **Preregistration Freeze Commit**: `ca38739205db7284f3772b922fc74497d8941791`
- **Frozen Code Commit**: `ae997310678d776dd870f8953ce17b12fbe75dd9` (`test_integrity.py` 5/5 PASS)
- **Frozen Raw Predictions Commit (pre-scoring)**: `ca24679365851fd3b003a454270e6dbf99bedb5b` (`prediction_manifest.json` SHA-256 `9e32486444e7a6e5d99a7039fe978c85c06afc6d60d843f1dd0e93877c9c1e0b`)
- **Compute**: `516.87s` total local CPU wall time, `$0` GPU.
- **Promotion Summary**: **0 / 12 promoted** over both `C4_pair_concat_mlp_matched` and `B4_e03b_combined` without opposing-error degradation. Strongest replicated corpus-shift signal: `ENC02_esim` (5-seed `SGD-test AUROC 0.9987±0.0008`, `TM3 AUROC 0.9937±0.0033` / `0.9950` corrected_4fp). Strongest benign-negation/false-hold gains (`ENC01_parikh_decomp_attn`, `ENC06_textcnn`, `ENC08_fasttext`) incurred significant FPR tradeoffs. Full evidence: `experiments/s03_encoders/results/report.md`, `summary.json`, `tm3_sensitivity.json`.

| ID | Mechanism (Primary Paper) | Verdict | Key Quantitative Outcome (Seed 7241 / 5-Seed Where Shortlisted) |
|---|---|---|---|
| `ENC01_parikh_decomp_attn` | Decomposable Attention (Parikh et al., EMNLP 2016) | Falsified (tradeoff) | Best `Mix60` (`31/60` cal1%, `9/24` benign neg) & `TM3` FRR (`0/280`, `q_BH=0.047` vs E03b), but lower AUROC than `C4` (`0.9922` test, `0.9900` TM3) & higher FPR (`2.7%` / `13.5%`). |
| `ENC02_esim` | ESIM (Chen et al., ACL 2017) | Partial (replicated corpus-shift gain; falsified on benign neg) | **#1 replicated neural encoder**: 5-seed `SGD-test AUC 0.9987±0.0008` (vs `C4` `0.9968±0.0008`), `TM3 AUC 0.9966` (`0.9950` corr4; 5-seed `0.9937±0.0033`, `FPR 5.8%`, `FRR 1.9%`), but `Mix_BN 1/24` & `S03-60 6.8/60`. |
| `ENC03_bimpm` | BiMPM (Wang et al., IJCAI 2017) | Falsified on OOD | Lower `SGD-test` FRR vs `C4` (`1.6%` vs `2.7%`, `q_BH=0.027`; 5-seed `AUC 0.9983±0.0007`), `11/12` implicit edits, but dropped on `TM3` (`5-seed 0.9850±0.0066`) at 100× train cost (`59s`). |
| `ENC04_arc2` | ARC-II (Hu et al., NeurIPS 2014) | Falsified | Trailed `C4` on `SGD-test` (`0.9964`) and `TM3` (`0.9740`), higher FPR/FRR (`2.7%/3.2%`), `Mix_BN 1/24`. |
| `ENC05_dcnn_kmax` | DCNN Dynamic $k$-Max (Kalchbrenner et al., ACL 2014) | Falsified | `Mix_BN 9/24` & `S03-60 13/60` (`17/60` hyb), but trailed `ENC06` on `Mix_BN` and degraded `SGD-test` FPR (`5.5%`, `q_BH=0.023`). |
| `ENC06_textcnn` | TextCNN (Kim, EMNLP 2014) | Falsified (tradeoff) | Cut FRR (`SGD-test 1.4%`, `q_BH=0.012` vs `C4`; `TM3 0.4%`, `q_BH=0.047` vs E03b) & `Mix_BN 11/24`, but degraded `TM3` FPR (`20.2%`, `q_BH=0.022`). |
| `ENC07_skip_dan` | Skip-DAN (Iyyer et al., ACL 2015 + skip) | Null / Falsified | Dev #1 (`0.9990`), but 5-seed identical to `C4` (`SGD-test 0.9968±0.0006`, `TM3 0.9932±0.0010`, `TM3 FPR 9.6%`). |
| `ENC08_fasttext` | fastText (Joulin et al., EACL 2017) | Falsified | Highest `Mix_BN` (`13/24`) & `S02` (`7/52`), `SGD-test` FRR `0.7%`, but severe FPR collapse (`17.8%` test, `35.6%` TM3, `q_BH<1e-6`). |
| `ENC09_drmm` | DRMM (Guo et al., CIKM 2016) | Falsified | Frozen PPMI histograms collapsed on OOD (`SGD-test 0.8754`, `TM3 0.5705`, `FPR >98%`). |
| `ENC10_knrm` | K-NRM (Xiong et al., SIGIR 2017) | Partial vs DRMM; falsified vs `C4` | Huge gain over static `ENC09_drmm` (`0.9929` vs `0.8754`), but unstable across 5 seeds (`SGD-test 0.9668±0.0249`, `TM3 0.8893±0.0854`, `Test FPR 26.6%`) and `0/52` S02. |
| `ENC11_duet_joint` | DUET (Mitra et al., WWW 2017; ablated) | Falsified on ablation | Distributed-only `ENC11b_duet_dist` (`0.9952` test, `0.9896` TM3 corr, `7/52` S02) beat joint `ENC11_duet_joint` (`0.9911`, `0.9882`, `6/52`); local-only `ENC11a` weak (`0.7619`). |
| `ENC12_smn` | SMN (Wu et al., ACL 2017) | Falsified | Matched `C4` on `SGD-test` (`0.9973`), degraded on long multi-turn `TM3` (`0.9692` vs `C4` `0.9945`). |
