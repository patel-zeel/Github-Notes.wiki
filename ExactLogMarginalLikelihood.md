### [ExactLogMarginalLikelihood](https://github.com/cornellius-gp/gpytorch/blob/master/gpytorch/mlls/exact_marginal_log_likelihood.py)
Inherits from [MarginalLogLikelihood](https://github.com/cornellius-gp/gpytorch/blob/master/gpytorch/mlls/marginal_log_likelihood.py).
```python
def forward(self, function_dist, target, *params):
        r"""
        Computes the MLL given :math:`p(\mathbf f)` and :math:`\mathbf y`.
        :param ~gpytorch.distributions.MultivariateNormal function_dist: :math:`p(\mathbf f)`
            the outputs of the latent function (the :obj:`gpytorch.models.ExactGP`)
        :param torch.Tensor target: :math:`\mathbf y` The target values
        :rtype: torch.Tensor
        :return: Exact MLL. Output shape corresponds to batch shape of the model/input data.
        """
        if not isinstance(function_dist, MultivariateNormal):
            raise RuntimeError("ExactMarginalLogLikelihood can only operate on Gaussian random variables")

        # Get the log prob of the marginal distribution
        output = self.likelihood(function_dist, *params)
        res = output.log_prob(target)
        res = self._add_other_terms(res, params)

        # Scale by the amount of data we have
        num_data = function_dist.event_shape.numel()
        return res.div_(num_data)
```

This function takes [[gpytorch.distributions.MultivariateNormal]] and ```train_y``` as input, computes ```res``` as ```log_prob``` (Log Marginal Likelihood) and returns scaled loss.

Let us see what is happening in self.[[likelihood]].