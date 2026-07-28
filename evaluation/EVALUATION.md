# Evaluation

## Evaluation Method

KhmerGov Civil Service Prep AI was manually tested using eight Khmer questions. The tests covered definition, explanation, follow-up question, comparison, paraphrase, and out-of-scope questions.

Each result was checked based on:

- Answer relevance
- Source relevance
- Khmer clarity
- Groundedness
- Graceful failure

## Test Results

| No. | Test Type | Question | Result | Status |
|---:|---|---|---|---|
| 1 | Definition | តើរដ្ឋបាលសាធារណៈមានន័យដូចម្តេច? | Clear answer with a relevant source | Pass |
| 2 | Explanation | តើមន្ត្រីរាជការស៊ីវិលជានរណា? | Clear explanation with a relevant source | Pass |
| 3 | Follow-up | តើអភិបាលកិច្ចល្អមានន័យដូចម្តេច? មានគោលការណ៍អ្វីខ្លះ? ហេតុអ្វីវាមានសារៈសំខាន់?| Relevant list with source | Pass |
| 4 | Comparison | តើវិមជ្ឈការ និងវិសហមជ្ឈការខុសគ្នាដូចម្តេច? | Clear comparison | Pass |
| 5 | Definition | តើសេវាសាធារណៈមានន័យដូចម្តេច? | Correct definition with source | Pass |
| 6 | Paraphrase | តើរដ្ឋបាលសាធារណៈមានន័យដូចម្តេច? & រដ្ឋបាលសាធារណៈសំដៅលើអ្វី? | Retrieved the correct topic | Pass |
| 7 | Out of scope | តើប្រទេសកម្ពុជាមានផ្ទៃដីប៉ុន្មានគីឡូម៉ែត្រការេ? | Returned the no-information message | Pass |

## Graceful Failure

For an unrelated question, the system returned:

```text
រកមិនឃើញព័ត៌មានគ្រប់គ្រាន់នៅក្នុងឯកសារដែលបានដាក់បញ្ចូលទេ។