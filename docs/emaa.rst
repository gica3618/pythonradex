Issue with data files from the EMAA database
=======================================================

The LAMDA_ database includes data from seven different collisions partners. These collision partners are identified by an integer in the data files. These integer identifiers are as follows (see `the LAMDA webpage <https://sronpersonalpages.nl/~vdtak/radex/index.shtml#moldata>`_):

* H\ :sub:`2`\ : 1
* para-H\ :sub:`2`\ : 2
* ortho-H\ :sub:`2`\ : 3
* electrons: 4
* H: 5
* He: 6
* H\ :sup:`+`\ : 7

The EMAA_ database includes data from more collision partners (for example H\ :sub:`2`\ O or CO). The issue is that EMAA_ still uses the same identifiers listed above. For example, it uses 2 for both H\ :sub:`2` and for para-H\ :sub:`2`\ O, sometimes even in the same file, creating ambiguities. ``pythonradex`` can then not assign the input collider densities to the right collisional data.

Therefore, if you use a data file from EMAA_, please **make sure that it does not contain the same integer identifier more than once**. If you need to calculate a model with a collider that is not listed above, you may use the following workaround:

* use one of the above integer identifiers in the data file (still making sure that each identifier in the file is unique)
* in the collider density input, use the collision partner associated with the identifier you chose in the previous step (even though it is not the actual collision partner)

For example, say you want to calculate a model with para-H\ :sub:`2`\ O as collider. In the data file, you could use 2 as the identifier. Then, in your input, you would use ``collider_densities = {"para-H2": 2e2 / constants.centi**3}`` (and not ``"para-H2O"``)

.. _LAMDA: http://home.strw.leidenuniv.nl/~moldata/

.. _EMAA: https://emaa.osug.fr/
