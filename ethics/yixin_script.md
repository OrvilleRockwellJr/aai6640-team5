NIST, Artificial Intelligence Risk Management Framework (AI RMF 1.0), NIST AI 100-1, January 2023.

nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf


Ethics script:
Hi, my name is Yixin.  I will talk about the implications of these results, and our suggested improvements. 

As described previously, we predict the next day's AAA price and the probability of finishing above all relevant strikes. Overall, the model does very well, with around 91% accuracy. However, this is only an overall figure.  Accuracy drops significantly, to around 80%, for all strikes 1 cent away from the previous day's closing price. It is desirable to have good accuracy at these prices, since that is likely to be of greatest interest. There have also been a number of days with very large changes in the wholesale price. For example, on 9 September it went up more than 7 cents, whereas our model predicted an increase of under 0.5 cents and attached high confidence to this. These days account for much of the difference between our model's error and that achieved by Kalshi. 

There are a number of classes of user who may be misled by high levels of stated confidence: anyone trading on the basis of the published probability, members of the public using the predicted price to guide spending decisions, and others publishing probabilities based on this one. 

Providing valid, reliable and well-understood outputs is the first principle in the NIST framework on managing AI risk, and includes adequate disclosure of the circumstances under which outputs may be unreliable. So we would suggest:  
-giving accuracy over past days and for various distances from the current price; 
showing reduced confidence for prices within 1 cent of current price, and following any significant change in wholesale prices; 
-giving a wider spread of likely prices following significant changes; 
-having an unobtrusive but obvious disclaimer that the prediction is not to be taken as investment advice; and 
-not fitting any aspect of our model to data in our final evaluation period. 

Ideally one would also like a reliable indication of confidence attached to each prediction, and this is something we would hope to achieve.
