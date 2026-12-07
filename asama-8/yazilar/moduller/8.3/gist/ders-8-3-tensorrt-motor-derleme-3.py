def ad_op(segment):
    """'/layer1/layer1.0/conv1/Conv_3' -> 'Conv'; 'node_Conv_5' -> 'Conv'."""
    son = segment.strip().split("/")[-1]
    son = re.sub(r"_\d+$", "", son)
    for op in ("BatchNormalization", "Conv", "Relu", "Add", "MaxPool", "GlobalAveragePool", "ReduceMean",
               "Flatten", "Reshape", "Gemm", "Identity"):
        if op in son:
            return op
    return son
