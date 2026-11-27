#import "@preview/faithful-acmart:0.2.0": *

#show: acmart.with(
  format: "sigconf",
  title: "Impact of DNA Translocation Speed on Compute to Basecall a Base",

  // These publication details are placeholders; use the values supplied by your venue.
  // acm-article: 1,
  // acm-year: 2026,
  // acm-month: 7,
  // doi: "10.1145/nnnnnnn.nnnnnnn",
  // copyright: "acmlicensed",
  nonacm: true,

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

= Methodology

In order to determine the relationship between DNA translocation speed through
the nanopore and the compute required to resolve each base from a read we first
need a good way to address the fundamental hurdle that is parameterizing a
basecalling algorithm on size. Obviously there is not going to be a clean way
to do this for discrete algorithms (name-non ML basecalling algorithms here),
but with in neural networks we find a clean solution. Most production
basecallers are deep-neural networks at the moments (including additionaly
components like transformers) (insert citation, just look at the ONT lineup),
and so both in terms of result applicability and computational efficiency
(compared to say trying to do something with program synthesis) using a neural
network parameterized on size is the most natural research direction. So to
begin we have a neural network parameterized on size which we expect to yield a
given accuracy level.

Size is a scalar value, and to fully parameterize a network from a scalar we
need to impose some additional assumptions to constrain the model in a way that
allows us to cleanly map a single scalar to a single model topology. We solve
this problem by adopting a fixed number of convolutional layers and then
choosing some distribution function keept constant across all translocation
speeds that specifies how parameters should be allocated across the model. 

With that problem solved we needed to figure out what the network should output
and how it ought to be trained. Fortunately, Oxford Nanopore Technologies
(ONT), the company that produces the nanopores our synthetic data is generated
for, provides a python training framework called Bonito with many utilities and
some base models. The model is a simplified version of Bonito's provided
models, in that it removes the sequence model (LSTM/Transformer) in the middle
of the layer stack #footnote[More similar to the LSTM based models since the
Transformer-based model only has a single convolutional layer]. So we end up
with some number of convolutional layers we distribute parameters across, a
dense layer, and at the end a CTC-CRF head. Thus the model has two pieces: an
encoder (the convolutional stack and the dense layer), and the CTC-CRF head.

Ultimately a basecaller needs to output a sequence of bases, this is what comes
out of the CTC-CRF head. The encoder is trained as a function to map from a
vector of chunk/window of samples to a state lattice. The original array of
samples (the ionic current values sampled at a particular rate from the
nanopore sequencer as the DNA strand translocates through the pore) is sliced
up into many overlapping chunks and each of those chunks is then fed to the the
model and becomes the weights for a layer in the state lattice describing the
possible sequences the read could correspond to. Conceptually each state in the
layer is bijectively mapped to a 5-mer (so we have $4^5$ states per layer), and
each of these states has transitions (5 transitions ${N, A, T, C, G}$ where $N$
means we emit no new base) from itself to the next layer. The encoder does not
output probabilities for these transitions, so the CTC-CRF head runs forward
and backwards algorithms over the state lattice to compute the marginal
probabilities for each state. Then Viterbi is run over the lattice to find the
most likely sequence (of transitions) which can be used to recover the DNA
sequence.

Onto data. As previously mentioned our data is synthetically generated, and
this is done using a tool called squigulator (insert citation). We generated
1000 reads for ONT's DNA R9.4.1 promethION sequencer (and additiona). 960 reads
were used for training and 40 were used for validation. Now importantly, what
we mean by accuracy in this paper. To compute the accuracy for a single read we
first perform a local alignment using Smith-Waterman #footnote[For mostly
correct reads it seems saner to use global alignment, but this accuracy
function needs to work across lower accuracy models for some of the experiments
and be fair. Consider for example a model that has a tendency to map a whole
bunch of the initial and final transitions to being null emissions, in such a
case we would want a local alignment done for fairest scoring.] to compare the
sequences as fairly as possible. Once we have a local alignment of the
reference (ground truth) and predicted sequence we can then count the number of
matches for the read $m$ and consider the number (fixme when I figure out how I
want to phrase this). Note that because we don't consider the unaligned ends in
the read accuracy metric (read identity) it is possible for a basecaller
predicting a subsequence of the reference and achieve 100% accuracy. To ensure
this isn't happening we compute coverage (the ratio of the reference sequence
accounted for by the predicted sequence). Our coverage for our runs was well
into the interval $[0.95, 1.0]$ so it was non issue (NOTE: maybe this should be
in results).

There are two pieces to the computational side of the question in a time
efficient manner that needed to be accounted for: the model and the search. We
have already accounted for the model, which gives us a framework for computing
the FLOPs/sample for a particular model size on a set of data. It introduces a
new problem though because we need our accuracy to be consistent across all our
translocation speeds and our model sizes may be different from speed to speed.
This becomes much more of a problem when considering the fact that we need
*find* a model that hits the target accuracy, and after training a model what
we ultimately end up with is in fact not the actual accuracy of a model for
that size but only a sample of the accuracy. Accuracy here is a stochastic
process of the model size, and for a different initialization of the weights we
could have obtained different accuracy for that same size. This coupled with
the fact training a basecaller is a relatively expensive operation (on the
order of minutes even with GPU acceleration) our search starts to become a very
expensive endevour. How can we go about it efficiently?

Consider the model a blackbox for the moment, we have a way to construct a
model from a scalar size input and then compute accuracy for it using our data.
For a model of a given size each accuracy we sample is going to be expensive so
a linear search over model size is not desireable. To address this we can take
advantage of a nice property of model size: increasing the model size will not
reduce the accuracy achievable on the model. (Technically in the classical
regime this is not exactly true since once you hit a certain point in training
the model will overfit the data, but in the overparameterized regime as long as
you keep training and can get past the hump a higher accuracy will be
achievable on the evaluation set.) The monotonicity of accuracy as a function
of model size means we may leverage the bisection method (binary search in
continuous domain) to find the model size which achieves a particular accuracy.
Of course to initialize a bisection two bounds on the continuous domain are
required. Its easy to find a lower bound parameter budget that cannot achieve
the target accuracy, we can then take that and grow iteratively grow it by some
factor (exponentially) to quickly find a model size that is able to overshoot
the target accuracy. Then once this initial bracketing is done we can perform
the bisection search stopping when the sampled accuracy is within some
tolerance (we went within 0.01 percentage points) of the target.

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
when searching. #footnote[The intuition for this being that if the model size yields an
accuracy of 40% and the target is 90%, one could be confident the target is not
achievable by the model size in question.]

There is another fundamental limitation of our search which that even when
accuracy is a nice strictly increasing function of the model size when we are
sampling. Consider first that $s in ZZ^+$, it adopts a finite number of values
and must change in discrete steps. There is no guarantee that there exists an
$s$ such that $E[A] = t$. Perhaps there are model sizes which can get
reasonably close to the target, but ideally we don't want any error with
regards to our estimate of the model size. To resolve this issue we can turn to
interpolation. Rather than needing to train a model of size $s$ of accuracy
exactly $t$ within some tolerance we can instead get reasonably close to the
target from either side and then linearly interpolate between the two values
#footnote[Here we could have opted to observe the curve of accuracy with
respect to model size, but given miniscule scale over which we are operating
any resonably smooth curve can be more than fairly approximated linearly.]
Interpolation can also help offset the computational burden quite a bit because
models the search doesn't need to sample as many times to get within a minicule
tolerance of the target (though as stated this may or may not be possible).

Finally if we were only to investigate one particular model configuration and
setup we would have grounds to claim any consistent relationship between
translocation speed and basecaller compute. Thus in addition to to the core
experiment (which the previous paragraphs assumed when explaining methodology)
we perfrom additional sweeps changing one additional parameter to verify
wether or not we have a relationship only under particular conditions.
Specifically we test two additional target accuracies, an alternative method
of distributing weights throughout the conv layers (according to a normalized
graph of $e^(-x)$), a different underlying pore chemistry, and a higher
sampling rate. These cover both aspects of the computational model and of the
physical hardware producing our signal data to provide us better grounds to
claim a significant relationship.

= Results

== Core Experiment
#figure(
  image("results/v3_base/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 93%, 4000kHz, R9, mostly linear weight distribution],
)

Looking at the model size as we would expect the model size we need to achieve
the 93% grows, and in fact it grows at a super-linear rate with respect to the
translocation speed. Despite this, our metric of interest, the compute
required to resolve a single base actually turns out to not be a monotonic
function. It instead ends up convex, which is contrary to the hypothesis
assuming that the FLOPs/base would be a monotonically increasing function of
translocatoin speed.

#figure(
  image("results/v3_base/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
) <core_bracket>

@core_bracket shows us the mean accuracies achieved by each of the straddling
models we use for interpolation to determine the model size which achieves the
target accruacy exactly. In addition to showing the mean accuracy of all 12
seeds for the model the plot also shows the 95% confidence interval to denote
our uncertainty. Remark the gradual change in certainty despite the fact that
we sample the same number of seeds for each model.

== Moderate Accuracy Level

#figure(
  image("results/v7_acc87/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 87%, 4000kHz, R9, mostly linear weight distribution],
) <fig_growth_moderate_acc>

The non-linear relationship seems to roughly hold for a small drop in the
target accuracy. It is much more pronounced here that compute per base is not
necessarily positively correlated with the translocation speed.


#figure(
  image("results/v7_acc87/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
)

We again see the trend where the confidence about the mean accuracy for a
model of fixed size increases along the translocation speed. It appears to be
a less pronounced narrowing than for the core 93% trial. The menas for the
high bracket for the 350 bps and 400 bps speeds is noticeably furthur from the
target than the others.

== Low Accuracy Level
#figure(
  image("results/v7_acc82/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 82%, 4000kHz, R9, mostly linear weight distribution across 3 conv layers],
)

The relationship is practically the same as the previous two experiments.

#figure(
  image("results/v7_acc82/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
)

The uncertainty with regards to the accuracy estimates shrinks much less
siginificantly with translocation speed this time.

== Alternative Weight Distribution
#figure(
  image("results/v7_exp/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 93%, 4000kHz, R9, exp like weight distribution],
)

The relationship appear the same as all the other experiments, though is most
similar to the 93% experiment.

#figure(
  image("results/v7_exp/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
)

Back up at 93% we see our brackets again showing that strong downward trend in
variance as the translocation speed increases.

== Different Pore Chemistry
#figure(
  image("results/v8_r10_4k/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 93%, 4000kHz, R10, mostly linear weight distribution],
) <fig_growth_pore_chem>

Similar results to the R9 chemistry. that little non-monotonicity of the model
size here is interesting to remark.

#figure(
  image("results/v8_r10_4k/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
)

We have much lower variance in the model accuracies yielded here than for the
original 83% run. We do see some of those mean accuracies deviating quite a
bit from the target but unlike the medium accuracy experiment, here it is the
low bracket that is straying.

== Higher Sample Rate
#figure(
  image("results/v8_r9_5k/relative_growth.svg"),
  placement: none,
  caption: [Relative Growth at 93%, 4000kHz, R9, mostly linear weight distribution],
) <fig_growth_high_sample>

Now this is very interesting. We have seen moderately small dips in the
previous experiments in the model size as accuracy is increasing but never
anything this dramatic. Additionally the samples per base is not monotonic
here, which is certainly not expected. This is notably different from all the
other graphs.

#figure(
  image("results/v8_r9_5k/bracket_accuracy.svg"),
  placement: none,
  caption: [Accuracy Uncertainty for each translocation speed],
)

Again is the pattern of the change in variance of the accurcies sampled as
translocation speed increases.

= Discussion

The hypothesis was incorrect. Translocation speed and compute required to
basecall a single base are related, but their relationship is non-monotonic.
It does seem to yet be convex though. 

Rather than determining the particular function, we can instead just remember
that our FLOPs per base is computed as the product of the model size and the
samples per base. 

With regards to the inconsistency of the samples/base in
@fig_growth_high_sample compared to all the other experiments we should note
that our samples / base are computed practically in each scenario on the
actual data we had (i.e. we counted all of the samples and all of the bases
and used that to measure the samples per base). It is very easy to
theoretically derive this function, it is simply $"sample_rate" / "bps"$ and
given that we hold sample rate constant within each experiment it makes sense
that we see a graph. The discreptancy may be due to the fact that
`--sample-rate` is listed as a developer option on the squigulator docs and
"[is] not much tested." @squigulator_man

Now the FLOPs per sample (model size) metric is fully determined by the data
and the search, and thus it is strongly related to the loss surface defined by
the model (which is what we're trying to leverange to our advantage). One would
expect model size to grow nicely with the translocation speed but
@fig_growth_high_sample (and to a much lesser extent @fig_growth_pore_chem and
@fig_growth_moderate_acc) seem to suggest that moving too slowly through the
pore is hard for the model. Upon furthur inspection this makes sense. The
number of kernels in a convolutional layer is not the only thing to its
parameterization, we must also supply the kernel sizes the stride. When
processing samples drawn from a slowly translocating DNA molecule the samples
affected by a single base span a much larger portion of the read.

For that reason its hard to state for certain the model size does or doesn't
monotonically increase with the translocation speed.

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
