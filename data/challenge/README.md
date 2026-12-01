# German name challenge set

173 short business-style texts (e-mails, letters, tickets, forms) with 160 gold person
names in 17 slices, each aimed at one known hard case for German name redaction. 35
texts contain no name at all and only measure false positives.

## Status

**DRAFT, not yet human-reviewed.** The texts were drafted by an LLM (Claude) and must be
reviewed line by line by a German speaker before any result on this set is published.
When the review is done, update this section with who reviewed it, when, and what changed.

## Format

`challenge_de.jsonl`, one JSON object per line:

```json
{"id": "title-01", "slice": "title", "text": "Termin bei Frau Dr. [[Anna Müller]] am 14.05."}
```

Names are wrapped in `[[...]]`. The loader (`src/piibench/datasets/challenge.py`) strips the
brackets and turns them into character offsets, so what you read is exactly what is scored.
All names are invented; any match with a real private person is coincidental.

## Slices

| Slice | What it tests |
|---|---|
| `full_name` | First + last name in ordinary business text (sanity check) |
| `first_name_only` | Informal internal mail: "Hallo Jana" |
| `surname_only` | "Herr Schmidt" without a first name |
| `common_noun_surname` | Surnames that are also nouns or adjectives: Koch, Wolf, Sommer, Richter |
| `common_noun_negative` | The same words used as nouns, **no names** (false positives only) |
| `title` | Academic and professional titles: Dr. med., Prof., Dipl.-Ing., Mag. |
| `hyphen_particle` | Hyphenated names and particles: Müller-Lüdenscheidt, von der Heide, de la Cruz |
| `umlaut_spelling` | ue/oe/ae transliteration, ß vs ss, Swiss spelling |
| `genitive` | Müllers Antrag, Annas Notiz |
| `initials` | A. Schmidt, Jana K., H.-J. Wiese |
| `signoff_header` | Sign-offs, e-mail headers, quoted replies |
| `lowercase_ocr_form` | Lowercase chat, ALL CAPS, OCR errors and hyphenation, form fields |
| `international` | Turkish, Polish, Arabic, Vietnamese, Greek, Ukrainian, Italian, Indian, Portuguese names |
| `email_org_negative` | Names inside e-mail addresses and company names (mostly no `PER`) |
| `street_place_negative` | Streets, squares and buildings named after people (mostly no `PER`) |
| `ambiguous_first_name` | First names that are also words: Ernst, Frank, Mark, Rosa, Kai |
| `multiple_names` | Lists of attendees, CC lines |

## Review checklist

For every line, check that:

1. The German is natural for business correspondence in DE/AT/CH.
2. Every person name is bracketed, and nothing else is.
3. Brackets follow [ANNOTATION.md](../../ANNOTATION.md): titles outside, genitive -s inside,
   initials inside, names in e-mail addresses / companies / streets **not** bracketed.
4. The line actually tests what its slice says.
