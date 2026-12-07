"""Document-level supervision scales, independent of model libraries."""


def component_scales(window_count, normalize_document=False):
    if window_count < 1:
        raise ValueError('A document must have at least one window')
    return (1 / window_count if normalize_document else 1., 1 / window_count)


def balanced_case_weights(rows, options):
    counts=[sum(row.get('sample_weight',1.) for row in rows if row.get('case_decision')==option)
            for option in options]
    total=sum(counts)
    if not total:
        raise ValueError('No known training case labels')
    return counts,[min(3.,max(.5,total/(max(c,1.)*len(options)))) for c in counts]
