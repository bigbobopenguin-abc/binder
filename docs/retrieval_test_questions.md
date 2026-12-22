# Binder retrieval test questions

40 questions used to measure Hit@5 (is the right page in the top 5 search results?).
Types: **direct** uses the documents' own words, **paraphrase** uses everyday words, **conflict** is where two documents disagree.

Baseline keyword search (BM25) result: Hit@5 82% overall, direct 92%, paraphrase 67%, MRR 0.62. The saved comparison scored hybrid at 95% and semantic at 97.5%. See `data/bm25_eval.json` for the updated offline run.

| # | Question | Type | Should find | BM25 rank |
|---|---|---|---|---|
| 1 | How do I load filament? | direct | MK4_Handbook_1.02.pdf p. 22, 23 | 2 |
| 2 | How do I unload filament? | direct | MK4_Handbook_1.02.pdf p. 24 | 1 |
| 3 | How do I change the nozzle? | direct | MK4_Handbook_1.02.pdf p. 12, 35 | 1 |
| 4 | What nozzle diameter is installed by default? | direct | MK4_Handbook_1.02.pdf p. 35 | 1 |
| 5 | How do I clean the textured print sheet? | direct | MK4_Handbook_1.02.pdf p. 10, 58, 59 | 1 |
| 6 | Can I use acetone on the satin sheet? | direct | MK4_Handbook_1.02.pdf p. 10, 58, 60 | 5 |
| 7 | What voltage does the printer need? | direct | MK4_Handbook_1.02.pdf p. 9 | not found (miss) |
| 8 | What does the selftest check when I first switch the printer on? | direct | MK4_Handbook_1.02.pdf p. 19, 28 | 1 |
| 9 | How do I update the firmware? | direct | MK4_Handbook_1.02.pdf p. 31 | 1 |
| 10 | How do I connect the printer to Wi-Fi? | direct | MK4_Handbook_1.02.pdf p. 34 | 1 |
| 11 | What nozzle and bed temperature should I use for PETG? | direct | MK4_Handbook_1.02.pdf p. 51 | 1 |
| 12 | How do I lubricate the bearings? | direct | MK4_Handbook_1.02.pdf p. 60, 61<br>Prusa_KB_Regular_Maintenance_MK4.pdf p. 1, 3 | 1 |
| 13 | How do I check the belt tension? | direct | MK4_Handbook_1.02.pdf p. 64 | 3 |
| 14 | What is the print volume of the MK4? | direct | MK4_Handbook_1.02.pdf p. 47 | 1 |
| 15 | How do I add supports in PrusaSlicer? | direct | MK4_Handbook_1.02.pdf p. 44, 45 | 3 |
| 16 | How do I export G-code from PrusaSlicer? | direct | MK4_Handbook_1.02.pdf p. 49 | 3 |
| 17 | What comes in the box with the printer? | direct | MK4_Handbook_1.02.pdf p. 14 | not found (miss) |
| 18 | How do I disconnect the power cable safely? | direct | MK4_Handbook_1.02.pdf p. 17 | 1 |
| 19 | Who do I contact in an emergency? | direct | PrusaMK4_SOP.pdf p. 1 | 4 |
| 20 | How should empty filament spools be recycled? | direct | PrusaMK4_SOP.pdf p. 4 | 1 |
| 21 | Plastic is not coming out of the nozzle | paraphrase | MK4_Handbook_1.02.pdf p. 29, 30, 62, 64 | 1 |
| 22 | My print won't stay stuck to the bed | paraphrase | MK4_Handbook_1.02.pdf p. 20, 21, 25, 26, 65 | not found (miss) |
| 23 | The first layer looks squashed or too high | paraphrase | MK4_Handbook_1.02.pdf p. 26, 29, 65 | not found (miss) |
| 24 | How do I get a finished part off the plate? | paraphrase | MK4_Handbook_1.02.pdf p. 27 | 1 |
| 25 | Is it okay to wipe the sheet with nail polish remover? | paraphrase | MK4_Handbook_1.02.pdf p. 10, 58, 59, 60 | 5 |
| 26 | Can I put a different size nozzle on? | paraphrase | MK4_Handbook_1.02.pdf p. 12, 35 | 1 |
| 27 | How do I get my print file onto the printer? | paraphrase | MK4_Handbook_1.02.pdf p. 32, 49<br>PrusaMK4_SOP.pdf p. 2 | 5 |
| 28 | Which plastic is easiest for beginners? | paraphrase | MK4_Handbook_1.02.pdf p. 22, 50 | not found (miss) |
| 29 | The fan keeps giving an error | paraphrase | MK4_Handbook_1.02.pdf p. 61, 63 | 5 |
| 30 | What should I do after the print is done before touching it? | paraphrase | MK4_Handbook_1.02.pdf p. 27<br>PrusaMK4_SOP.pdf p. 3 | not found (miss) |
| 31 | Can I print from an SD card? | conflict | PrusaMK4_SOP.pdf p. 2<br>MK4_Handbook_1.02.pdf p. 15, 32, 49, 63 | 1 |
| 32 | Does the extruder gear need oil? | paraphrase | MK4_Handbook_1.02.pdf p. 61 | 2 |
| 33 | Why are the layers of my print shifted sideways? | paraphrase | Prusa_KB_Layer_Shifting.pdf p. 1, 2<br>MK4_Handbook_1.02.pdf p. 64 | 1 |
| 34 | How tight should the belts be? | direct | Prusa_KB_Layer_Shifting.pdf p. 5, 6<br>Prusa_KB_Regular_Maintenance_MK4.pdf p. 3<br>MK4_Handbook_1.02.pdf p. 64 | 1 |
| 35 | How do I check the motor pulley set screws? | direct | Prusa_KB_Layer_Shifting.pdf p. 2, 3, 5, 7, 8 | 1 |
| 36 | How do I clean the hotend? | direct | Prusa_KB_Regular_Maintenance_MK4.pdf p. 1<br>MK4_Handbook_1.02.pdf p. 62 | 2 |
| 37 | What tools do I need for regular maintenance? | direct | Prusa_KB_Regular_Maintenance_MK4.pdf p. 1 | 1 |
| 38 | What should I check every year? | paraphrase | Prusa_KB_Regular_Maintenance_MK4.pdf p. 4 | 5 |
| 39 | Can I clean the steel sheet with window cleaner? | paraphrase | Prusa_KB_Regular_Maintenance_MK4.pdf p. 2<br>MK4_Handbook_1.02.pdf p. 10, 58 | 1 |
| 40 | My print moved halfway through | paraphrase | Prusa_KB_Layer_Shifting.pdf p. 1, 2, 4, 6 | not found (miss) |

BM25 rank = position of the first correct page in the keyword search results (1 is best). A miss means no expected page appeared among the first five passages.
Source: `tests/retrieval_questions.json`; results: `data/retrieval_eval.json`; run `python scripts/eval_retrieval.py`.
