from training import screened_adapter as sa
sa.MODES=('fusion',)
sa.train(sa.BATCH/'training_data/full_fusion_002',sa.BATCH/'training/full_adapter_002',epochs=15)
