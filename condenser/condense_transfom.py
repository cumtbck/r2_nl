from data.transform import transform_covid, transform_pathmnist

def get_train_transform(
    dataset,
    augment=True,
    from_tensor=True,
    size=28,
):
    if dataset == "covid":
        train_transform, _ = transform_covid(augment=augment, from_tensor=from_tensor)
    elif dataset == "pathmnist":
        train_transform, _ = transform_pathmnist(augment=augment, from_tensor=from_tensor, size=size)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return train_transform, _
