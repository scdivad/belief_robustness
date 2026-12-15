Raw Wikidata query results for the recall experiment, Stage 2 (2026-12-14), from the QLever Wikidata endpoint (https://qlever.dev/api/wikidata, the redirect target of
https://qlever.cs.uni-freiburg.de/api/wikidata). Written by scripts/prep_recall_stage2.py; data only, parsed as text, never executed.

eligible.tsv: every human (P31 Q5) with at least 5 sitelinks, a date of birth (P569), an occupation (P106), a place of birth (P19) with a country (P17), and an English
  label or, failing that, the language-neutral "mul" label (Wikidata moved many common names to "mul", e.g. Roger Federer's; requiring "en" drops them). The query is in the script.
eligible_en_only.tsv: the first version of that query, English labels only (superseded; kept for the record).
Other files: name counts (humans holding each sampled name as label or alias, en and mul), occupations, countries, descriptions, sports, offices, notable works,
demonyms and country names, and the check of the invented names against every Wikidata item's label and alias.
