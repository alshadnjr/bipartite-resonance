# Design notes

Scope: the recommendation cards on the Discover page.

## Rules

- Every recommendation says why, in one sentence, before showing any number.
- The sentence uses facts from the data: who is similar, which songs are shared, and what they did.
- The full working is one click away, and its numbers add up to the score shown.
- Never describe a score as something it is not. It is a weighted sum, not a count of people.
- Plain words: "songs you share", not "intersection".

## Style

These cards keep the current MelodyMap theme in `style.css`. A wider visual redesign needs its own pull request and approval.

## Accessibility

- Reasons are text, not colour or icon only.
- The details use Streamlit's expander, which works with the keyboard.
