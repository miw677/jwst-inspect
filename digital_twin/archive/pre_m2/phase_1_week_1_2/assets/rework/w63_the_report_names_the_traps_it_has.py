"""w63: the review report describes the hard negatives with the fields the hard negatives have.

The report's findings section names the traps the scored population carries by reading r['trap'] from each row.
No row has ever had a `trap` field: they carry the token that appears in the leaf name, the class the reference
says the mesh is not, and the class it actually is. The expression is inside a set comprehension, so with an
empty population it never evaluates and the report renders. This run's asset yields 66 of them, and the report
stopped on the first one at step 65 of 65, with every measurement in the run already made.

A trap is a token and the class it is not — "mirror in a mesh the reference places outside mirror" — so that is
what the sentence says, from the two fields that carry it.
"""

OLD = '''{', '.join(sorted({r['trap'] for r in hard_negative_rows}))}'''
NEW = '''{', '.join(sorted({f"the token {r['token']} in a mesh the reference places outside {r['not_class']}" for r in hard_negative_rows})) or 'this asset contains none'}'''


def apply(nbk):
    nbk.sub(OLD, NEW)
