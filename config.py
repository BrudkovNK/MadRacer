from omegaconf import OmegaConf

config = {
    'general': {
        'experiment_name': '200e',
        'seed': 37,
        'name': 'dink',
        'last_name': 'dink_last',

    },
    'paths': {
		'path_to_validation': '/home/dinzhir/MadRacer/validation/',
		'path_to_output': '/home/dinzhir/MadRacer/output/',
		'path_to_noise_model': '/home/dinzhir/MadRacer/noise_catboost.cbm',
		'path_to_gap_model': '/home/dinzhir/MadRacer/gap_closer_catboost.cbm',
        'path_to_test': '/home/dinzhir/MadRacer/train_small/',
        'path_to_train': '/home/dinzhir/MadRacer/train_small/',
        'path_to_checkpoints': '/home/dinzhir/MadRacer/checkpoint/',
        'path_to_sumbits': '/home/dinzhir/MadRacer/sumbits/',
        'path_to_log_train': '/home/dinzhir/MadRacer/log/log_train/',
        'path_to_log_val': '/home/dinzhir/MadRacer/log/log_val/',
        'path_to_log': '/home/dinzhir/MadRacer/log/',
        'path_to_weights': '/home/dinzhir/MadRacer/weights/dink(8).th',
        'path_to_mask': '/home/dinzhir/MadRacer/mask',
        'path_to_holes':'/home/dinzhir/MadRacer/holes',
        'path_to_tester':'/home/dinzhir/MadRacer/tester',
        'path_to_shum':'/home/dinzhir/MadRacer/synthetic_false_positives/',
    },
    'training': {
        'num_epochs': 20,
        'early_stopping_epochs': 10,
        'lr': 3e-3,
        'threshold': 0.01,
        'mixed_precision': True,
        'gradient_accumulation_steps': 8,
        'clip_value': 2,

        'debug': False,
        'number_of_train_debug_samples': 5000,
        'number_of_val_debug_samples': 1000,

        'device': 'cpu',
        'save_best': True,
        'save_last': False,
    },
    'dataloader_params': {
        'batch_size': 3,
        'num_workers': 4,
        'pin_memory': False,
        'persistent_workers': True,
        'shuffle': False,
        'drop_last': True,
    },
    'split': {
        'all_data_train': False,
        'n_splits': 5,
        'folds_to_train': [2, 3, 4, 0, 1],
        'folds_to_submit': [2, 3, 4, 0, 1],
        'already_split': False,
    },

    'model': {
        'freeze_batchnorms': False,
        'scales': [512, 768, 1024],
        'sandy_color': [42, 108, 140],
        'green_color': [34, 139, 34],
        'size': 1024,
        'shape': (1024,1024)
    },
    'boosting': {
        'iterations':10000,
        'lr':0.03,
        'loss_function':'Logloss',
        'depth':4,
        'eval_metric':"AUC",
        'auto_class_weights':"Balanced",
        'random_seed':0,
        'verbose':100,
        'early_stopping_rounds':100,
        'threshold': 0.75,
        'threshold2': 0.07,
        'grow_policy':'SymmetricTree',
        'bootstrap_type':'Bayesian',
        'use_best_model':True,
        'cat_features':["has_path"],
    },

    'augmentations': {
        'augmen': False,
        'bias': 1.6,
        'std':  3.2,
        'size': 255.0,
    },
    'optimizer': {
        'name': 'AdamP',
        'params': {
            'lr':  3e-3,
            'betas': (0.9, 0.999),
            'weight_decay':1e-2
        },
    },
    'scheduler': {
        'warmup_scheduler': True,
        'warmup_epochs': 5,
        'warmup_multiplier': 100,
        'name': 'CosineAnnealingLR',
        'interval': 'epoch',
        'params': {
            'T_max': 4,
            'eta_min': 1e-5,
        },
    },
    'loss': {
        'name': 'focal+cldice+tversky',
        'params': {
            'focal_alpha': 0.25,
            'focal_gamma': 2.,
            'tversky_alpha':0.3,
            'tversky_beta':0.7,
            'smooth': 1e-6,
            'eps':1e-7,
        }
    },
    'metric': {
        'name': 'IoU',
        'params': {
        },
    },
    'logging': {
        'prints': True,
        'tensor_board': True
    },
}

config = OmegaConf.create(config)
