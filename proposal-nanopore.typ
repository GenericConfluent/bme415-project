

= A. Core Project Idea

*Proposed Research Question.* How does compute to basecall for a single base at a particular level of accuracy scale with translocation speed (bp/s).

Originally I was going to propose an investigation into read speed limits but the question was not well-defined and a much better defined variant was explored in "Models and information-theoretic bounds for nanopore sequencing" @mao2018modelsinformationtheoreticboundsnanopore which I did not read in full because it was 59 pages and not related to the final question.

*One-sentence Project Idea.* Vary the translocation speed for a nanopore, then observe how this impacts the amount of computation (FLOP#strong[s]) required to get a call per base in the average case.

= B. Instructor Criteria

*Novelty/Curiosity.* Most papers I came across where generally putting forth new sequencer designs (biological or solid state) or coming up with new algorithms to perform basecalling (I'm including consensus calling in here aswell). There are also existing papers talking about how trasnlocation speed affects accuracy but seemingly not about how it affects impacts the computation.
 
*Importance/Motivation.* The conversion of raw signal to concrete bases is a bottleneck in the sequencing pipeline for high accuracy workflows. Understanding the impact of translocation speed on the signal could be helpful in optimizing the speed of the overall end to end sequencing pipeline. And minimizing the sequencing time is highly beneficial because DNA sequencing can be applied in critical care settings @gorzynski2022ultrarapid.

*Knowledge Gap.* The impact of translocation speed on basecalling compute with accuracy held constant.

*Why the Gap Exists.* Accuracy is of much greater concern in DNA sequencing than speed and has a greater effect on speed since your desired accuracy constrains your translocation speed. "A major bottleneck for the further progress of this technology is the noise that is present in the ionic current recordings, because it limits the signal-to-noise ratio (SNR) and thereby the effective time resolution of the experiment." @fragasso2020noise

The other reason is that basecalling models are trained to basecall for a fixed translocation speed which gets baked into the model weights. So its not immediately obvious how you could go about evaluating the effect of translocation speed on compute requried to reach a given accuracy.

*Approach/Hunch.* Observe how much compute a particular basecalling model needs to reach a given accuracy for a translocation speed and then observe how compute scales. This is problematic because it requires you to come up with a reasonable way to compare the resource usage of different basecalling algorithms. To fix this we could create a simple basecalling model and train it per translocation speed, iteratively growing the model until it hits a specified accuracy. Then we could fairly easily count operations required for evaluation.

*Data Availability.* ONT provides a dataset of kmer models, and there is a piece of software which can generate raw nanopore reads. Described in section D.

*Computational/Technical Feasibility.* Sampling test sequences to feed into the basecallers is computationally easy. And the basecallers we are testing are ML models which even for those including trasnformers will generally run in polynomial time so this is also computationally easy. Despite this the models are large (and we are going to be training $((400 - 50)/10 + 1)k = 8k$ where k is the average number of traning attempts it requires for us to reach the target accuracy for the basecalling model) and we would need GPU compute to get this done in any reasonable amount of time.
 
*Scope/Deliverability*. A results table and graphic showing if/how computation scales with translocation speed (impact of bp/s on FLOPs for the basecalling model).

*Course Relevance.* Very intimately connected to module 1 and weakly to module 2 (in that we are investigating a post processing computational step to DNA/RNA sequencing). There is unfortunately not much relation to the other modules though.

*Potential Finding/Outcome.* I'm heavily inclined to think translocation speed will be independent of compute required to resolve the bases in particular for the ML heavy architectures which should run in constant time or only scale with sequence length which should be dictated by the sampling rate. But who knows? Maybe we'll be surprised.

= C. Literature Check
#bibliography("nanopore.bib", full: true)

#table(
  columns: 5, 
  table.header(
    [\#],
    [Paper / Year],
    [What it did],
    [Our Difference],
    [Gap Relationship],
  ),
  // =====================
  [1], [@mao2018modelsinformationtheoreticboundsnanopore in 2018], 
  [Devised a model for the information channel going from a concrete window over DNA bases to the observed current and used that model to give information theoretic bounds on how much information can be reliably extracted.], 
  [We focus on the impacts of translocation speed on compute resquired with accuracy held constant.],
  [This is a highly related paper which again focuses primarily on accuracy rather than compute. It does however give a good model for the information channel which we could use to help us reason about the problem.],
  // =====================
  [2], [@fragasso2020noise in 2020], 
  [Investigated the impact of noise on the signal-to-noise ratio in nanopore sequencing and proposed methods to improve the accuracy of basecalling under noisy conditions.], 
  [Again we are focused on completely different variables],
  [This paper provides insights into the effects of noise on sequencing accuracy, which is relevant to our study of how translocation speed affects computational requirements while maintaining accuracy.],
  // =====================
  [3], [@singh2023polymer in 2023], 
  [Reviewed existing research on controlling translocation speed through the nanopore.], 
  [We are doing an experimental study to measure impacts of varying translocation speed whereas this paper is more concerned with how we can fix trasnlocation speed.],
  [This paper provides a review of the existing research on controlling translocation speed, which does not address our specified gap.],
  // =====================
  [4], [@delahaye2021sequencing in 2021], 
  [Evaluated the accuracy of ONT's MinION across various sequences of prokaryotic and eukaryotic organisms and identified biases in the sequencer.], 
  [Again we are concerned with how computation scales rather than accuracy, though this paper briefly does mention how they found that the "raw electrical signal associated to deletion of at least 5 bases showed that the
translocation rate was at least twice as fast on deleted parts."], 
  [Yet another paper which is principally concerned with accuracy rather than compute (though focusing on the bias aspect)],
  // =====================
  [5], [@spealman2020inverted in 2020], 
  [Describes how DNA sequences of a particular form (inverted duplicated DNA) tank accuracy of basecalling by increasing translocation speed through the pore.], 
  [We focus on computation and are focused on translocation speed as a variable rather than a confounder.], 
  [Does not address our gap but again accuracy is directly adjacent to computation],
  // =====================
  [6], [@noakes2019increasing in 2019], 
  [Designs a technique to increase accuracy by varying the voltage across the nanopore.], 
  [Computation. Everybody is focused on improving accuracy to make the long read sequencing more practically useful. We are interested in how compute scales.], 
  [This tecnhique does impact translocation speed but again this is not directly relevant to our gap.],
  // =====================
  [7], [@luan2012slowing in 2012], 
  [Reviewed methods to slow down translocation speed to that sensors could take more samples per kmer.], 
  [Same thing as above.], 
  [This paper is concerned with the physical aspects of slowing translocation, we again, are interested in computational implcations of a given choice of translocation speed.],
)

= D. Data & Method Plan
*Primary Datasets.* ONT provides a public MPL licensed dataset @kmer_models_data which contains a mapping between a ground truth DNA or RNA sequence and the "expected level table [...] in standard units." Though these measurements exist at only two translocation speeds. We can generate as much raw signal data as we want using squigulator @gamaarachchi2023squigulator. Importantly for squigulator is that it allows us to generate data for a particular translocation speed (`--bps <int>` flag).
 
*Comparison/Control Group* We will first measure the algorithms at a baseline speed of 50 bp/s and then move in 10 bp/s increments until we hit 400 bp/s to observe how total time is changed.

*Main Variables/Features.* The translocation speed is the principal indpendent variable. The dependent variable will be the number of floating point operations required to run the basecaller to a given accuracy.

This will also be tested across two basecallers (D, Bonito @bonito_code) to see if it impacts any of them.

*Main Analysis Workflow.* 
1. Fix translocation speed and accuracy.
2. Start with a training a tiny basecalling model and grow it until it reaches the target accuracy.
3. Record the number of FLOPs required to evaluate the model.
4. Repeat for all translocation speeds we are evaluating.

*Tools/Algorithms.* ONT `Bonito` @bonito_code is an open source PyTorch based framework for training basecallers (ONT also provides `Dorado` @dorado_code but it is optimized for models evaluation in production, whereas we principally need to train). `squigulator` @squigulator_code can get us the raw signal data but outputs `.blow5` files.  We can then use a utility `slow5tools` @slow5tools_code to convert the `blow5` (binary SLOW5) files to `.fast5` which is the format that Bonito expects.

