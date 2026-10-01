= What is the question?

What is the theoretical reading speed limit for a nanopore sequencer? Or rather
is there a limit at all? Where a nanopore sequencer may be any third generation
solid state or biological DNA sequencer which threads a DNA molecule through a
tiny pore and reads the bases by observing a change in current.

= Why is it Important?

(this is vaugue and needs to be expanded upon)

One reason is to know where research effort towards improving this sequencing
technology should be devoted. If we have hit the maximum limit in reading speed
research effort should be devoted to improving other aspects of these
sequencers. If we have not hit the limit, we should push for faster readers
since a faster reading speed.

A more compelling reason is that of precision medicine. If you intake a patient
into a hospital and they are in some kind of deteriorating condition you need
to begin some course of treatment. Knowing the particular genetic makeup of an
individual could be useful in choosing which drugs to administer. Which has
implications for the patients health, and also the reputation of and monetary
loss suffered by the hospital.

FIXME some papers on speed sequencing: 
- https://link.springer.com/article/10.1186/s40246-023-00522-3
- https://www.nejm.org/doi/full/10.1056/NEJMc2112090
- https://www.nature.com/articles/s41587-022-01221-5

= What is the gap it fills in current knowledge? (novelty)

Current sequencer papers generally focus on what is feasible to produce with
current methods and technology. 

This research instead would consider the physical constraints of using a
voltage to distinguish between bases and how third generation sequencers would
ideally operate to minimize overall read time.

= How will we answer the question?

Probably can go faster. Why? Sequencers slow down the read rate in order to get
many samples for a single base pair to deal with noise. As this happens all the
other base pairs are sitting around empty not being read.

If we craft an array of sequencers which take fewer samples you could then take
samples in parallel increasing read latency for a single base pair but
significantly increasing throughput and cutting time as a result.

Depending on the array structure we come up with it could raise various
computational and biological questions. How do you combine the sensor data from
multiple sensors? Is there a feasible biological route to produce this
theoretical sequencer or are there practical limitations that prevent it from
being realized? Would this be better as a biological nanopore or a solid-state
nanopore?

And to answer these various sub questions we can draw on the different modules
of the course.

Data: TODO

Methods: 


