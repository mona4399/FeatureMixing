<div align="center">

<h1>Extremely Simple Multimodal Outlier Synthesis for Out-of-Distribution Detection and Segmentation</h1>

<div>
    <a href='https://www.linkedin.com/in/moru-liu-a124a5246' target='_blank'>Moru Liu</a><sup>1</sup>&emsp;
    <a href='https://sites.google.com/view/dong-hao/' target='_blank'>Hao Dong</a><sup>2</sup>&emsp;
    <a href='https://www.linkedin.com/in/jessica-kelly-a15b84113' target='_blank'>Jessica Kelly</a><sup>3</sup>&emsp;
    <a href='https://people.epfl.ch/olga.fink?lang=en' target='_blank'>Olga Fink</a><sup>4</sup>&emsp;
    <a href='https://www.professoren.tum.de/en/trapp-mario' target='_blank'>Mario Trapp</a><sup>1,3</sup>
</div>
<div>
    <sup>1</sup>Technical University of Munich, <sup>2</sup>ETH Zurich, <sup>3</sup>Fraunhofer IKS, <sup>4</sup>EPFL
</div>


<div>
    <h4 align="center">
        • <a href="https://arxiv.org/abs/2505.16985" target='_blank'>NeurIPS 2025</a> •
    </h4>
</div>



<div style="text-align:center">
<img src="featuremixing.jpg"  width="70%" height="100%">
</div>

---

</div>

Feature Mixing randomly selects a subset of N feature dimensions from each modality and swaps them to obtain new features, which are then concatenated to form the multimodal outlier features.

## Code
### An Example of Feature Mixing in 1D and 2D
```
featuremixing_example_1D_2D.py 
```


### Multimodal OOD Detection

Follow the instructions in [MultiOOD](https://github.com/donghao51/MultiOOD) to prepare the dataset and setup the environments.

#### HMDB51 as ID



```
cd OOD_detection/HMDB-rgb-flow/
```


Train the Far-OOD model using A2D and Feature Mixing for HMDB:

```
python train_video_flow.py --dataset 'HMDB' --lr 0.0001 --seed 0 --bsz 16 --num_workers 10 --use_single_pred --use_a2d --a2d_max_hellinger --a2d_ratio 0.1 --use_featuremixing --max_ood_hellinger --a2d_ratio_ood 1.0 --ood_entropy_ratio 1.0 --nepochs 50 --appen '' --save_best --save_checkpoint --datapath '/path/to/HMDB51/' 
```


Save the evaluation files for HMDB:
```
python test_video_flow.py --bsz 16 --num_workers 2 --dataset 'HMDB' --appen 'a2d_fm_best_' --resumef '/path/to/model_best.pt'
```

Save the evaluation files for UCF:
```
python test_video_flow.py --bsz 16 --num_workers 2 --far_ood --dataset 'HMDB' --ood_dataset 'UCF' --appen 'a2d_fm_best_' --resumef '/path/to/model_best.pt'
```

Save the evaluation files for HAC:
```
python test_video_flow.py --bsz 16 --num_workers 2 --far_ood --dataset 'HMDB' --ood_dataset 'HAC' --appen 'a2d_fm_best_' --resumef '/path/to/model_best.pt'
```

Save the evaluation files for Kinetics:
```
python test_video_flow.py --bsz 16 --num_workers 2 --far_ood --dataset 'HMDB' --ood_dataset 'Kinetics' --appen 'a2d_fm_best_' --resumef '/path/to/model_best.pt'
```

Save the evaluation files for EPIC:
```
cd OOD_detection/EPIC-rgb-flow/
```
```
python test_video_flow_epic.py --bsz 16 --num_workers 2 --far_ood --dataset 'HMDB' --ood_dataset 'EPIC' --appen 'a2d_fm_best_' --resumef '/path/to/model_best.pt'
```


Evaluation for UCF (change `--ood_dataset` to UCF, EPIC, HAC, or Kinetics):
```
python eval_video_flow_far_ood.py --postprocessor ebo --appen 'a2d_fm_best_' --dataset 'HMDB' --ood_dataset 'UCF' --path 'HMDB-rgb-flow/'
```



### Multimodal OOD Segmentation
See [OOD_segmentation/README.md](OOD_segmentation/README.md) for data preparation, training and evaluation.

The **CARLA-OOD** dataset is now available:  
https://huggingface.co/datasets/Mona4399/CARLA_OOD


## Citation

If you find our work useful in your research please consider citing our [paper](https://arxiv.org/abs/2505.16985):

```
@article{liu2025fm,
    title={Extremely Simple Multimodal Outlier Synthesis for Out-of-Distribution Detection and Segmentation},
    author={Liu, Moru and Dong, Hao and Kelly, Jessica and Fink, Olga and Trapp, Mario},
    journal={arXiv preprint arXiv:2505.16985},
    year={2025}
}
```

## Related Projects

[MultiOOD](https://github.com/donghao51/MultiOOD): Scaling Out-of-Distribution Detection for Multiple Modalities

[DPU](https://github.com/lili0415/DPU-OOD-Detection/): Dynamic Prototype Updating for Multimodal Out-of-Distribution Detection

[NNG-Mix](https://github.com/donghao51/NNG-Mix): Improving Semi-supervised Anomaly Detection with Pseudo-anomaly Generation

[Survey](https://github.com/donghao51/Awesome-Multimodal-Adaptation): Advances in Multimodal Adaptation and Generalization: From Traditional Approaches to Foundation Models

## Acknowledgement

Many thanks to the open-source projects [SimMMDG](https://github.com/donghao51/SimMMDG) and [MultiOOD](https://github.com/donghao51/MultiOOD).
