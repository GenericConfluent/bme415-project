= Overview 

This is a breif summary of each of the runs. It contains logfiles from script
outputs (ending in `.log`). And additionally contains `.jsonl` files
containing data for all model produced during the search (not just the ones
that we compute our final results from).

= Prototype

These files were overwritten by earlier versions of the code. But very similar
to the v1 sweep. The objective was figuring out how parameters should be
distributed across the model as well as figuring out what accuracy could be
feasibly achieved. (This is where the 93% came from, a 400 (or perhaps 450 bps)
run where the model was able to achieve ~94%). linear-neg as a distribution was
chosen.

= V1

This was the first full training run. It took about 2h of time on a single
3060 TI to complete and provided a very rough noisy estimate of the
relationship between translocation speed and FLOPs/base.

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

- Large margins 

- Search Inefficiency.

= V2 

This was the set of training runs created after the meeting where we noted the
strange dip in the data and were unsure of the dip that was occuring in the
data.

The goals of the run were to determine wether or not it was feasible to train

Changes:


= V2

= V4

= V5

= V6

= V7

