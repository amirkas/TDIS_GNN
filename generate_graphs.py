



def generate_plots(run_num : int):


    model = TdisGRNN(
        in_state_dim=3,
        out_state_dim=128,
        equivariant_edge_dim=3,
        num_subgraphs=21,
        num_iters=1,
        attention_heads=1,
        hidden_state_mlp_dims=[32, 64, 64, 128],
        residual=True,
        bias=False
    ).cuda()

    model_run_dir = os.path.join("/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/runs_v2/TdisGRNN", f"run_{run_num}")
    model_state_path = os.path.jin(model_run_dir, "model_state_dict.pth")

    model.load_state_dict(torch.load(model_state_path, weights_only=True))

    criterion = F.binary_cross_entropy_with_logits
    
    dataset = TdisDataset(root="/global/cfs/cdirs/m3763/amir/workspace/GNN/TDIS/gnn/data")
    dataset = dataset.shuffle(return_perm=False)

    assert isinstance(dataset, Dataset)
    train_dataset = dataset.index_select(slice(None, 160, None))
    valid_dataset = dataset.index_select(slice(160, None, None))

    train_loader = DataLoader(dataset=train_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)
    validation_loader = DataLoader(dataset=valid_dataset, shuffle=False, batch_size=BATCH_SIZE, follow_batch=BATCH_KEYS)

    tau = config['tau']
    tau_factor = config['tau_factor']
    tau_end = config['tau_end']
    tau_epochs_before_update = config['tau_epochs_before_update']
    pos_weight_factor = config['pos_weight_factor']

    tau_step = (tau - tau_end) / NUM_EPOCHS

    num_pos_edges = 0
    num_neg_edges = 0
    for d in dataset:
        num_pos_edges += torch.nonzero(d.edge_labels).sum()
        num_neg_edges += torch.nonzero(d.edge_labels == 0).sum()

    pos_weight = torch.Tensor(pos_weight_factor * num_neg_edges / num_pos_edges)

    run_writer.add_text('ModelConfig', str(summary(model)))
    run_writer.add_text(
        'SoftmaxTemp',
        (
            f"Start temperature: {tau}\n"
            f"Temperature Growth Factor: {tau_factor}\n"
            f"Epochs before temp update: {tau_epochs_before_update}\n"
            f"Tau end: {tau_end}"
        ),
    )
    run_writer.add_text('Optimizer', str(optimizer))