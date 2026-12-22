```
SUPPLEMENTARY MATERIAL
"The hydrogen atom and central potentials written as oscillators"
D. Ousmane Samary

These programs check the formulas of the article numerically or by computer
algebra. No proof depends on them.

  check-1-operators-motion.py     Lemma 3.1, Remark 3.2, Prop. 4.1(b),
                                  fields (7.5), classical motion (Prop. 6.1)
  check-2-hydrogen.py             Lemma 4.2, Theorem 7.1, formulas (5.3), (5.8)
  check-3-central-potentials.py   Theorem 5.1 for other potentials,
                                  Tables 3 and 4
  check-4-second-construction.py  Section 10
  output.txt                      output of the four programs

Usage: python3 check-1-operators-motion.py   (no argument)
Needs Python 3 with numpy, scipy, sympy and mpmath.
Tested with numpy 2.5.3, scipy 1.18.1 and sympy 1.14.0.

Names in the programs: u and v stand for y^1 and y^2. The comments and
messages are in French.
```
