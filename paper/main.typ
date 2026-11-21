#import "@preview/faithful-acmart:0.2.0": *

#show: acmart.with(
  format: "sigconf",
  title: "Writing ACM papers with faithful-acmart",

  // These publication details are placeholders; use the values supplied by your venue.
  acm-article: 1,
  acm-year: 2026,
  acm-month: 7,
  doi: "10.1145/nnnnnnn.nnnnnnn",
  copyright: "acmlicensed",

  authors: (
    (
      name: "Ariana Soltani",
      note: [Both authors contributed equally.],
      email: "???",
      // In a journal title block, an affiliation closes the group of authors above it.
      affiliation: (
        institution: "University of Alberta",
        city: "Edmonton",
        country: "CA",
      ),
    ),
    (
      name: "Matthew Power",
      note: [Both authors contributed equally.],
      email: "mcpower1@ualberta.ca",
      // In a journal title block, an affiliation closes the group of authors above it.
      affiliation: (
        institution: "University of Alberta",
        city: "Edmonton",
        country: "CA",
      ),
    ),
  ),
  abstract: [
    This guide shows how to write an ACM-style paper with faithful-acmart.
    It explains the document settings and demonstrates headings, figures, tables, equations, citations, and theorems.
    Open its source file, main.typ, to copy or change an example.
  ],
  keywords: ("Scaling", "Basecalling", "Translocation Speed", "Compute"),
)

= Introduction

= Methods

TODO: describe datagen

There are two pieces to the computational side of the question in a time
efficient manner that needed to be accounted for: the search and the model.

Consider the model a blackbox for the moment, and assume we have a way to
construct a model from a scalar size input and then compute some arbitrary
accuracy metric for it using our data. For a model of a given size each
accuracy point we sample is going to be expensive so a linear search over model
size is not desireable. To address this we can take advantage of a nice
property of model size: increasing the model size will not reduce the accuracy
achievable on the model. (Technically in the classical regime this is not
exactly true since once you hit a certain point in training the model will
overfit the data, but in the overparameterized regime as long as you keep
training and can get past the hump a higher accuracy will be achievable on the
evaluation set.) This property means we leverage the bisection method (binary
search in continuous domain) to find the model size which achieves a particular
accuracy. Of course to initialize a bisection two bounds on the continuous
domain are required. Its easy to find a lower bound parameter budget that
cannot achieve the target accuracy, we can then take that and grow iteratively
grow it by some factor (exponentially) to quickly find a model size that is
able to overshoot the target accuracy. Then once this initial bracketing is
done we can perform the bisection search stopping when the sampled accuracy is
within some tolerance (we went within 0.01 percentage points) of the target.

Now some care needs to be taken when working with these accuracies because the
accuracy for a particular model is a random variable because each training run
the model is randomly initialized with a different set of parameters. Hence
when measuring for a single model size it is necessary to retrain the model
multiple times to deal with the stochasticity. Additionally it can be a
complicating factor for the bracketing and bisection (e.g. it is possible that
in the bracketing stage a model could get unlucky and sample an unusually high
accuracy which a model of that particular size would not on average be able to
achieve causing many bisection iterations to be run.) The method we use to
mitigate this issue is to compute a 95% confidence interval over our multiple
accuracy samples ensure that when terminating bracketing or the bisection that
the target accuracy lies outside of the confidence interval. In fact this
approach also gives us a nice way to sample a variable number of accuracies
when searching. (The intuition for this being that if the model size yields an
accuracy of 40% and the target is 90%, one could be confident the target is not
achievable by the model size in question.)

he core experiment defined a convolutional seqdist model composed of an
encoder and seqdist piece. 

The encoder is a simplified version of 


= Results

= Discussion

= Conclusions

= References


= Reference of things we can do (delete at end)
= Start your paper

Typst compiles a `.typ` text file into a PDF.
The faithful-acmart package supplies ACM journal and conference layouts, including author information, captions, and bibliography styles based on LaTeX acmart.

Edit the settings at the top of `main.typ`, then replace the text below them with your paper.
The companion file `refs.bib` holds bibliography entries.
Run `typst compile main.typ` to build the PDF with the command-line compiler.

Use Typst 0.14 or later and install the fonts listed in the #link("https://github.com/fzaiser/faithful-acmart")[package README] before compiling.

== The import and show rule

The first line imports the package; keep `*` to include its citation and bibliography functions.
The `#show: acmart.with(...)` rule applies the layout.
Keep one such rule and put your settings inside its parentheses.

In Typst, `#` introduces a function call or other code.
Use quotes for plain text, as in `title: "My paper"`, and square brackets for content that can include formatting, as in `abstract: [My summary.]`.

== Choose a format and add authors

Choose the format requested by your venue; @formats lists common choices.
This guide uses `format: "acmsmall"`.
If you omit `format`, the package uses `"manuscript"`.

Replace the sample names, email addresses, and affiliations in `authors`.
Every affiliation you supply needs a `country`.
The authors of this guide share an affiliation: in a journal title block, put it on the last author in the group.
Identical `note` values share a footnote mark.
Set `corresponding: true` on at most one author.

= Write the body

Write paragraphs as ordinary text, with a blank line between them.
Start a line with `=`, `==`, or `===` for a section, subsection, or third-level heading.
The package supplies the numbering, fonts, and spacing for the chosen format.

== Figures and references

Use `figure` to add a caption and number to an image or diagram, as in @compilation.

#figure(
  stack(
    dir: ltr,
    spacing: 8pt,
    box(inset: 6pt, stroke: 0.5pt)[main.typ],
    [→],
    box(inset: 6pt, stroke: 0.5pt)[Typst],
    [→],
    box(inset: 6pt, stroke: 0.5pt)[main.pdf],
  ),
  placement: none,
  caption: [Compiling a Typst source file produces a PDF.],
) <compilation>

Replace the diagram with `image("plot.png", width: 6cm)` to use your own image file.
The label `<compilation>` after the figure lets `@compilation` insert its number in the text.
Use the same label-and-reference pattern for tables and theorems.

=== Placing figures
Set `placement: none` to keep a figure with its explanation, as above, or `placement: top` to let it float to the top of a page or column.
This paragraph also demonstrates a third-level heading: to let the heading share a line with its paragraph, leave no blank line between them in the source.

== Tables

Use `tabular` inside `figure` for a numbered table with its caption above, as in @formats.

#figure(
  tabular(
    columns: 3,
    toprule(),
    [Format],
    [Columns],
    [Typical use],
    midrule(),
    [`manuscript`],
    [1],
    [Review manuscript],
    [`acmsmall`],
    [1],
    [Journal article],
    [`sigconf`],
    [2],
    [Conference paper],
    bottomrule(),
  ),
  placement: none,
  caption: [Three commonly used formats; the README lists all supported formats.],
) <formats>

Read the cells in the source from left to right, with three cells per row.
The rule helpers add horizontal lines and the spacing used by booktabs tables.
Pass `columns` directly to `tabular` so it can identify the header row.

== Equations, theorems, and proofs

Put math between dollar signs: `$n + 1$` produces $n + 1$.
Add spaces inside the dollar signs for a displayed equation; the proof below contains one.
Use `theorem` for a numbered statement and `proof` for its proof; the optional `name` gives the statement a name.

#theorem(name: "Sum of consecutive integers")[
  For every positive integer $n$, the sum of the integers from $1$ to $n$ is $n(n + 1) / 2$.
] <sum-theorem>

#proof[
  Let $S = 1 + 2 + dots + n$.
  Add this sum to the same terms in reverse order, pairing each term with its counterpart:
  $ 2S = (1 + n) + (2 + (n - 1)) + dots + (n + 1) = n(n + 1). $
  Divide by two.
]

Writing `@sum-theorem` produces @sum-theorem.
Numbers update when you insert or move statements and restart in each section.
Lemmas, definitions, and the other numbered theorem environments share the same counter.

= Cite sources

Replace the two example articles in `refs.bib` with your sources.
Each entry has a key, such as `Kahn1962`, that connects citations to the reference list.

Here are three ways to cite those entries:

- `@mackenzie2023nanopore` gives a single citation: @mackenzie2023nanopore
- `@Kahn1962[p. 558]` adds a page number: @mackenzie2023nanopore[p. 558].
- `#cite(<Kahn1962>, <Tarjan1972>)` groups sources: #cite(<mackenzie2023nanopore>, <goenka2022accelerated>).

When an author's name belongs in the sentence, use `cite-text`.
For example, `#cite-text(<Kahn1962>)` produces #cite-text(<mackenzie2023nanopore>).
The reference list at the end of this guide comes from `#bibliography("refs.bib")`.
Keep that call after the body of your paper.

References use ACM's BibTeX style by default.
Set `cite-style: "author-year"` on the show rule if your venue requests author–year citations.

= Prepare a submission

Use your venue's instructions to choose the format and review settings.
These options have separate effects:

- `anonymous: true` hides authors in the title and PDF author metadata, and suppresses content inside `acks`.
  Wrap identifying passages in `anon` to replace them in anonymous mode; other body text remains visible.
- `review: true` adds line and page numbers and uses acmart's review list spacing.

For example, `#anon[Our project website]` becomes “ANONYMIZED” in anonymous mode.

Replace the sample journal, volume, issue, article number, DOI, and copyright settings with the values supplied for your paper.
For conference papers, use `conference` and `booktitle` to describe the proceedings.
Set `nonacm: true` while trying the layout if you want to suppress ACM publication notices.

The README links to the full reference, including ACM classification concepts, translated abstracts, and publication notices.
Check your PDF after changing formats; TeX and Typst can produce different line and page breaks.

#acks[
  Put acknowledgments inside `acks`, as this paragraph is, so the package can omit them in anonymous mode.
]

#bibliography("nanopore.bib")
