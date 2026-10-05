= A. Core Project Idea

*Proposed Research Question.* What translocation speed (bp/s) minimizes the compute required to concretely resolve a single base?

What I mean by concretely resolve is just to convert from the raw electric signal to a final answer for which base a particular nucleotide holds.

Originally I was going to propose an investigation into read speed limits but the question was not well-defined and a much better defined variant was explored in "Models and information-theoretic bounds for nanopore sequencing" @mao2018modelsinformationtheoreticboundsnanopore which I did not read in full because it was 59 pages and not related to the final question.

*One-sentence Project Idea.* Take some basecalling models and consensus calling models and vary the translocation speed, then observe how this impacts the amount of computation required to get a consensus call per base in the average case.

= B. Instructor Criteria

*Novelty/Curiosity.* Most papers I came across where generally putting forth new sequencer designs (biological or solid state) or coming up with new algorithms to perform basecalling (I'm including consensus calling in here aswell). There are also existing papers talking about how trasnlocation speed affects accuracy but seemingly not about how it affects impacts the time.
 
*Importance/Motivation.* The conversion of raw signal to concrete bases is a bottleneck in the pipeline. Understanding the impact of translocation speed on the signal could be helpful in optimizing the speed of the overall end to end sequencing pipeline. And minimizing the sequencing time is highly beneficial because DNA sequencing can be applied in critical care settings @gorzynski2022ultrarapid.

*Knowledge Gap.* The impact of translocation speed on basecalling compute with accuracy held constant.

*Why the Gap Exists.* Accuracy is of much greater concern in DNA sequencing than speed and has a greater effect on speed since your desired accuracy constrains your translocation speed. "A major bottleneck for the further progress of this technology is the noise that is present in the ionic current recordings, because it limits the signal-to-noise ratio (SNR) and thereby the effective time resolution of the experiment." @fragasso2020noise

The other reason is that basecalling models are trained to basecall for a fixed translocation speed which gets baked into the model weights. So its not immediately obvious how you could go about evaluating the effect of translocation speed on compute requried to reach a given accuracy.

*Approach/Hunch.* Observe how much compute a particular basecalling model needs to reach a given accuracy for a translocation speed and then observe how compute scales. This is problematic because it requires you to come up with a reasonable way to compare the resource usage of different basecalling algorithms. To fix this we could create a simple basecalling model and train it per translocation speed, iteratively growing the model until it hits a specified accuracy. Then we could fairly easily count operations required for evaluation.

*Data Availability.* ONT provides a dataset of kmer models as well as some basecallers which are open source. And there is a piece of software which can generate raw nanopore reads. Described in section D.

*Computational/Technical Feasibility.* Sampling test sequences to feed into the basecallers is computationally easy. And the basecallers we are testing are ML models which even for those including trasnformers will generally run in polynomial time so this is also computationally easy. Despite this the models are large and we would need GPU (ideally an Nvidia A100 or H100) compute to run thousands evaluations per model in a reasonable amount of time.
 
*Scope/Deliverability*. A results table showing if/how computation scales with translocation speed.

*Course Relevance.* Very intimately connected to module 1. There is unfortunately not much relation to the other modules though.

*Potential Finding/Outcome.* I'm heavily inclined to think translocation speed will be independent of compute required to resolve the bases in particular for the ML heavy architectures which should run in constant time or only scale with sequence length which should be dictated by the sampling rate. But who knows? Maybe we'll be surprised.

= C. Literature Check
#bibliography("nanopore.bib", full: true)

The most directly relevant papers are @singh2023polymer which breifly touches on the relationship between translocation speed and accuracy: "the foremost challenge in sequencing a polymer at the level of individual monomers accurately is the rapid rate of translocation. In order to obtain reliable sequencing, this speed has been slowed down by approximately three orders of magnitude." But again, this project is instead intrested in the impact of translocation speed on compute operations with accuracy held constant.

= D. Data & Method Plan
*Primary Datasets.* ONT provides a public MPL licensed dataset @kmer_models_data which contains the bijective mapping between a ground truth DNA or RNA sequence and the "expected level table [...] in standard units."  We can generate as much raw signal data as we want using squigulator @gamaarachchi2023squigulator. Importantly for squigulator is that it allows us to generate data for a particular translocation speed (`--bps <int>` flag).
 
*Comparison/Control Group* We will first measure the algorithms at a baseline speed of 50 bp/s and then we can increment by 10 bp/s to observe how total time is changed.

*Main Variables/Features.* The translocation speed is the principal dependent variable. This will also be tested across two basecallers (Dorado @dorado_code, Bonito @bonito_code) to see if it impacts any of them.

*Main Analysis Workflow.* Clone and build each basecaller and run it on some randomly sampled DNA sequence and the associated current values generated from the loaded 260bps and 400bps kmer models. We will run it on say 10000 random samples from each in a row to account for OS scheduling, and then standardize the runtimes to account for any differences between the algorithm or implementation langauge which can be easily done in Python. If there is a statistically significant difference between the runtimes for different translocation speeds we can then be confused.

*Tools/Algorithms.* Python can be easily used for analysis with any of its auxilary data science libraries: numpy, polars/pandas, etc. Practically we just need to average across a whole bunch of times. We are using open source basecalling models, we could either measure raw execution time with a system utility or instrument the source code to measure within the process itself (though it would make measuring user time annoying).
