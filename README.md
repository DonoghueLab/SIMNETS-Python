# SIMNETS-Python
The purpose of this toolbox is to generate dimensionality-reduced Neuron **Sim**ilarity **Net**work (SIMNET) Maps from spike train data, facilitating visualization and further analysis. 

### Installation ###
The latest version of SIMNETS-Python can be installed with:

```$ pip install https://github.com/DonoghueLab/SIMNETS-Python/zipball/master```

NOTE: this package is currently under development and may be unstable across versions.

### Usage ###
First we instantiate the SIMNETS object. 
```py 
from simnets import SIMNETS
model = SIMNETS(st_dist='victor-purpura', unit_dist='correlation', projection='TSNE')
```
Spike train distance `st_dist`, neuron-neuron distance `unit_dist`, and dimensionality reduction `projection` all have several options available through string arguments. 

The next step is to load spiking data into the model. Timestamps for each spike train must be loaded into a nested list. The outer list indexes neurons, while the inner list indexes trials. 

```py
model.fit(spike_train_data)
```
Finally we plot the results:
```py
model.plot()
```

#### CITATION OF WORK ####
Please cite the DOI for the SIMNETS pre-print and the DOI for the Software Repository (doi: 'assignment pending') when using this software and/or this analysis framework for analyzing your own data. Please contact the authors listed below if you are considering using the demo datasets included in this repository for purposes other than testing the code. 

[1] SSIM and SIMNETS Analysis Toolbox: DOI: ( 'assignment pending')  

[2] bioRxiv Pre-print: Jacqueline Hynes, David Brandman,  Jonas Zimmerman, John Donoghue, Carlos Vargas-Irwin (2018). **SIMNETS: a computationally efficient and scalable framework for identifying networks of functionally similar neurons** . DOI: https://doi.org/10.1101/463364) 

[3] Vargas-Irwin, C. E., Brandman, D. M., Zimmermann, J. B., Donoghue, J. P., & Black, M. J. (2015).  **Spike Train SIMilarity Space (SSIMS): A Framework for Single Neuron and Ensemble Data Analysis (2014).** 

This toolbox integrates two algorithms to achieve the dimensionality-reduced Similarity Maps:

[4] Victor, J D and K P Purpura (1996). **Nature and precision of temporal coding in visual cortex: a metric-space analysis”. In: Journal of Neurophysiology** 76.2, pp. 1310–26.

[6]Van der Maaten, Laurens J P and Geoffrey E Hinton (Nov. 2008). **Visualizing High-Dimensional Data Using t-SNE**. In: Journal of Machine Learning Research 9, pp. 2579–2605.