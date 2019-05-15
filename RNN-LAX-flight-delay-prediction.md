Testing
![f1]

$$ \begin{aligned}
p(\theta, \alpha, \beta \vert y) &\propto p(\alpha, \beta) p(\theta \vert \alpha, \beta) p(y \vert \theta, \alpha, \beta)\\
&\propto p(\alpha, \beta) \prod_{j=1}^{47}\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\theta_j^{\alpha-1}(1-\theta_j)^{\beta-1} \prod_{j=1}^{47}\theta_j^{y_j}(1-\theta_j)^{n_j-y_j}\\
\text{And using the prior, } p(\alpha, \beta) \propto (\alpha + \beta)^{-\frac{5}{2}} \text{, we have}\\
&\propto (\alpha + \beta)^{-\frac{5}{2}} \prod_{j=1}^{47}\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\theta_j^{\alpha-1}(1-\theta_j)^{\beta-1} \prod_{j=1}^{47}\theta_j^{y_j}(1-\theta_j)^{n_j-y_j}
\end{aligned} $$


[f1]: http://chart.apis.google.com/chart?cht=tx&chl=m=\frac{m_0}{\sqrt{1-{\frac{v^2}{c^2}}}}