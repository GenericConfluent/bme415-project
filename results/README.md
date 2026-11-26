# Overview 

This is a breif summary of each of the runs. It contains logfiles from script
outputs (ending in `.log`). And additionally contains `.jsonl` files
containing data for all model produced during the search (not just the ones
that we compute our final results from).

# Prototype

These files were overwritten by earlier versions of the code. But very similar
to the v1 sweep. The objective was figuring out how parameters should be
distributed across the model as well as figuring out what accuracy could be
feasibly achieved. (This is where the 93% came from, a 400 (or perhaps 450 bps)
run where the model was able to achieve ~94%). linear-neg as a distribution was
chosen.

# V1

This was the first full training run. It took about 2h of time on a single
3060 TI to complete and provided a very rough noisy estimate of the
relationship between translocation speed and FLOPs/base.

Results: Validated the hypothesis somewhat except for the initial dip seen in
compute per base the defects made it difficult to trust the results.

Problems:

- Varying parameters in the last layer of the model resulted in variation of
  the size of the dense layer at the end of the network and at this point in
  time only the convolutional layers were used to compute the FLOPs/sample
  (model size).

- linear-neg as a parameter distribution imposed a minimum on the size of the
  last parameter in the conv stack AND only allowed relatively large discrete
  jumps along the accuracy function surface preventing. It so happened that the
  250 and 300 bps runs ended up finding the same model topology because it was
  the nearest representable model to 93% in both cases.

- Noise. As stated previously, because the model only sampled a single point
  per spot on the accuracy function (which is a stochastic process of the model
  size) hence there was a great deal of uncertainty 

- Large margins.

- Roughly 2x model size growth when the bracketing stage was increasing by 2x
  when trying to find the initial boundaries to perform the bisection making
  the particular growth observed highly suspect given the large margins between
  the accuracy of the trained models and 93%. Up to +/-1% error.

# V2

This was the set of training runs created after the meeting where we noted the
strange dip in the data and were unsure of the dip that was occuring in the
data.

The goals of the run were to determine wether or not it was feasible to train
models up to 95% accuracy and to properly sample multiple models to reduce
noise in the results.

Fixed:

- Proper run with 12 samples (seeds) per model size. Also now enabled computing
  an confidence interval around our measured values.
- Held the parameters in the last convolutional layer constant.
- Decreased tolerance for accepting a model to +/- 0.1 percentage points.

Problems:

- Search Inefficiency and devoted compute to distributions of parameters that
  really made no sense (linear-pos, normal) according to intuition and general
  ML practice.

- Discretly representable models not falling on the the target exactly was
  still a problem and the u-shape was still present. Even searching 8 straight
  hours on a single model size (400bps w. 95% target) was useless because most
  average accuracies simply are not mappable to an integer model size.

- 95% accuracy could not be hit on normal and linear-pos distributions because
  they are not sane ways to organize the weights within a model.

# V3

This was the final version of the core experiment whose results are going into
the paper. With the linear-neg distr, 93% target accuracy, on the dna-r9-prom
basecaller current data and 5 convolutional layers. These measurements include 

Fixed:

- Noticed that when the sample is far from the target accuracy and we are not
  taking samples for the final result, we don't necessarily need to train all
  12 models to conclude that we are above or below the actual model size. (i.e.
  we could sample a 40% accuracy and be nearly certain that we need to increase
  the model size to get closer to the 93% target.)
- Stopped training models for normal and positive linear distributions.
- Distributed training for models overseen by an orchestrator in order to run
  training in parallel across as many machines as were available.
- Gave up trying to sample a single point at the target accuracy. Decided
  instead to straddle it closely on either side and then interpolate to compute
  what the accuracy should be.

# V4
Auxillary Experiment. These are attempts to train basecallers for lower
accuracies (87% and 82%)to see the impact on the relationship.

Problems:
- The accuracies even for the smallest models were hitting ~90% easily and the
  optimizer was taking large jumps around the target accuracies because of the
  loss function being steep around them.

# V5
Auxillary Experiment. Training the 93% model on R10 platform data to
understand wether or not the results were nanopore-dependent.

# V6
Auxillary Experiment. Training the model with a different (but still sane)
distribution of target shape exp(-x) (with a fixed size final conv layer). To
have reasonable results showing that the relationship between per base compute
and model size were not distribution dependent.

# V7

Combined results from V4, V5, and V6 with some code changes for the
orchestrators directives. (Better job distribution across machines, ignoring
the R10 platform training for the moment, etc).
