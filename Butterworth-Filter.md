# Generate signal and applying bandpass filter

Assume that we have a 2-seconds signal made up of 8-Hz and 15-Hz, with a sample rate of 1000. 

```python
signal_original = generate_signal(length_seconds=2, sampling_rate=1000, frequencies_list=[8,15])
```

![generated signal](https://user-images.githubusercontent.com/1694368/87027047-29372800-c20f-11ea-9538-7fb6c583076a.png)

Our objective is to apply a bandpass filter to remove the 15-Hz frequency. Let's design a 4th-order Butterworth bandpass filter with a lower cutoff frequency of 5 Hz and a higher cutoff frequency of 10 Hz. 

```python
signal_bandpassed = butter_bandpass_filter_signal_1d(signal, lowcut=5, highcut=10, sample_rate=1000, order=4, verbose=True)
```

And this is the signal after applying the bandpass filter.

![bandpass signal](https://user-images.githubusercontent.com/1694368/87027094-381dda80-c20f-11ea-948e-c17e904109a5.png)

This signal looks like a sine wave, but is this the 8-Hz frequency we are looking for? Let's generate 8-Hz signal and compare their cosine similarity:

```python
signal_8hz = generate_signal(length_seconds=2, sampling_rate=1000, frequencies_list=[8])
cosine_similarity = dot(signal_8hz, signal_bandpassed)/(norm(signal_8hz)*norm(signal_bandpassed))
print(cosine_similarity)
```

The cosine similarity between the generated 8-Hz signal and the filtered signal is `0.9710581029664447`.

We can also plot the frequencies in the signal by applying Fast Fourier transform. The original signal consists of 8-Hz and 15-Hz, whereas the filtered signal contains 8-Hz.

![fft](https://user-images.githubusercontent.com/1694368/87027122-466bf680-c20f-11ea-8c8d-dbcdc601973c.png)

## Inspect frequency response

It is important to inspect the frequency response of the bandpass filter to ensure that the filter are we using is fitting. This is the frequency response of the bandpass filter we have created above. 

![frequency response of the filter](https://user-images.githubusercontent.com/1694368/87027154-51bf2200-c20f-11ea-88d4-96a9b293c75d.png)

Minimally, we expect to see the blue line to go up and cut across the orange horizontal line at the lower cutoff frequency (5-Hz). Likewise, we expect the blue to go down and cut across the higher cutoff frequency (10-Hz). 

## A negative example

Let's generate another bandpass filter, changing from 4th order to 5th order.

```python
signal_bandpassed = butter_bandpass_filter_signal_1d(signal, lowcut=5, highcut=10, sample_rate=1000, order=5, verbose=True)
```

This is the generated frequency response based on this configuration.

![frequency response 5th order](https://user-images.githubusercontent.com/1694368/87027177-5daae400-c20f-11ea-8749-b7e33a930457.png)

As a result, the filtered signal isn't something that we wanted. This is because the 5th order is might be too high for a narrow bandpass (5 to 10 Hz).

![5th order output](https://user-images.githubusercontent.com/1694368/87027209-6b606980-c20f-11ea-9ee6-f7612b58d711.png)

# Code

```python
from torchsignal.datasets.generate import generate_signal
from torchsignal.preprocessing.bandpass.butterworth import butter_bandpass_filter_signal_1d
from numpy import dot
from numpy.linalg import norm

signal_original = generate_signal(length_seconds=2, sampling_rate=1000, frequencies_list=[8,15])
signal_bandpassed = butter_bandpass_filter_signal_1d(signal_original, lowcut=5, highcut=10, sample_rate=1000, order=4, verbose=True)
signal_8hz = generate_signal(length_seconds=2, sampling_rate=1000, frequencies_list=[8])
cosine_similarity = dot(signal_8hz, signal_bandpassed)/(norm(signal_8hz)*norm(signal_bandpassed))
print(cosine_similarity)
```

Notebook: [butterworth-filter.ipynb](https://github.com/jinglescode/torchsignal/tree/master/examples/butterworth-filter.ipynb)