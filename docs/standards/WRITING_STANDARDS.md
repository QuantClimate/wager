# Writing Standards

Editorial conventions for documentation, tutorials, READMEs, and prose in `wager`. These standards apply to both human contributors and agents when drafting or reviewing documentation.

## Sentences and paragraphs over lists

Write documentation in complete sentences and coherent paragraphs rather than bullet points or lists. Prose forces ideas to connect logically and reads more naturally in tutorials and conceptual guides. Reserve lists for genuinely parallel reference items, such as API indices or function parameter listings, where prose would obscure structure rather than clarify it.

## Avoid bolding keywords

Do not bold key terms, lead-in phrases, or concepts in body prose to manufacture visual hierarchy. Rely on clean section headings, clear topic sentences, and direct phrasing to guide the reader. Use inline code formatting only for literal identifiers, syntax, and commands, and italics sparingly for genuine emphasis or technical terms being introduced for the first time.

## Use parentheses sparingly

Use parentheses in prose sparingly and only when genuinely necessary. Material that matters belongs in the main sentence or its own sentence, and material that does not belong there should be cut rather than tucked into an aside. Reserve parentheses for literal code signatures, mathematical notation, and author-year citations where syntax requires them.

## Precision and exact quantities

State concrete measurements rather than vague qualifiers. Avoid phrases such as "much faster", "significantly lower", or "substantially better"; state the measured figure directly, such as "1.7x faster" or "reduces Monte Carlo standard error by 38%". Where a quantity is produced by code in a tutorial, compute it in the notebook and interpolate the result rather than transcribing an approximate value by hand.

## British English

Use British English consistently across all documentation, tutorials, READMEs, and docstrings (`maximise`, `minimise`, `normalise`, `centred`, `behaviour`), matching the spelling convention used across `wager` identifiers and error messages.

## Notebook output and MyST-NB

Avoid `print(...)` statements in documentation notebooks. Lean on MyST-NB's native display functionality instead: end code cells with bare expressions so objects render through their rich `_repr_html_()` representations, and bind scalar or tabular values with `myst_nb.glue` so they can be interpolated directly into prose via `{glue:text}` or `{glue:figure}`.

## Attribution and citations

Never misattribute existing methods, definitions, algorithms, or results as original to `wager`. Credit prior work explicitly and cite the primary source using `{cite:t}` backed by an associated `refs.bib` file wherever appropriate.
