#import "header.typ": proposal-header
#set page(
  paper: "us-letter",
  margin: (x: 2cm, top: 2cm, bottom: 2cm),
)
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true)

#proposal-header(
  title: "Proposal: Basecalling Compute by Polymer Translocation Speed Through Nanopore",
  class: "BME 415 - Design and Analysis of Bioinformatics Algorithms",
  authors: (
    "Ariana Soltani",
    "Matthew Power"
  )
)

#show link: it => {
  set text(fill: rgb("1e40af")) 
  underline(it)
}

*Proposed Research Question.* How does compute (FLOPs) to basecall for a single base for a particular level of accuracy scale with translocation speed (bp/s) through a nanopore?

*Motivation.* Processing raw current fluctuations into bases can be a bottleneck in the nanopore sequencing pipeline when targeting high accuracy reads (e.g. ONT's SUP mode) taking significantly longer than obtaining the current data in the first place. DNA/RNA sequencing is foundational to Bioinformatics since it is required before we are able to construct phylogentic trees, analyze how proteins fold, etc. It is also of interest within precision medicine where overall sequencing time can start to matter @gorzynski2022ultrarapid @goenka2022accelerated.

*Gap.* Within the realm of basecalling research most papers are focused on either proposing new basecalling algorithms or finding techniques to improve accuracy (by for example investigating the effects of translocation speed on accuracy) @luan2012slowing @noakes2019increasing @spealman2020inverted @delahaye2021sequencing. Investigating how translocation speed impacts compute has not been clearly studied, presumably because there are many different basecalling algorithms and models tied to a particular translocation speed which makes figuring out compute required at a particular translocation speed non-trivial.

*Methodology.* Build a Transformer based Neural Network parameterized on size as a generic basecaller stand-in. Then using current fluctuation data for a particular translocation speed start with a minimal model and iteratively grow the model until it is able to basecall at a target accuracy. With the model for the translocation speed in question we may then count the number of floating point operations required to evaluate the model on an input and determine how many of those operations are required for our singular base. Then time permitting, interpreting our results in light of fundamental limitations @fragasso2020noise @mao2018modelsinformationtheoreticboundsnanopore of the sequencer to capture the relevant patterns that make basecalling possible in the first place.

*Deliverable.* A results table and graphic showing the relationship between compute and translocation speed for fixed accuracy on our generic basecaller.

*Data.* Using squigulator @gamaarachchi2023squigulator  we may generate as much novel nanopore signal data as we desire for a particular translocation speed (via the `--bps <int>` flag @squigulator_code). Then using `slow5tools` @slow5tools_code we can convert the generated `.blow5` to `.fast5` usable by ONT Bonito @bonito_code.

*Work Distribution.* We will both design the generic basecaller. Matthew will convert the design into Python with PyTorch and Ariana will prepare the raw data for each level. We will split the discrete set of translocation speeds we are testing and each handle training the models for our assigned translocation speeds and measuring the floating point operation count. Finally we will both copy our results into the paper and together finish the final write up.

A larger (and older) version of this proposal can be accessed via #link("https://drive.google.com/file/d/1gitoPfMnVy_1nU0cU2M74JFEDPwMJeWh/view?usp=drive_link")[Google Drive].

#bibliography("nanopore.bib", full: true)