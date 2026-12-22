"""Bound YOLO mask allocations for dense IHC patches."""
from copy import copy

import torch
import torch.nn.functional as F
from ultralytics.engine.results import Results
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import RANK, ops
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.metrics import mask_iou
from ultralytics.utils.ops import xyxy2xywh
from torch.utils.checkpoint import checkpoint

from .model import nucleus_polygons


class NucleusPredictor(SegmentationPredictor):
    """Decode the standard YOLO masks in chunks, retaining only original-pixel contours."""

    def postprocess(self, preds, img, orig_imgs):
        batches = ops.non_max_suppression(preds[0], self.args.conf, self.args.iou,
                                           agnostic=True, max_det=self.args.max_det,
                                           nc=len(self.model.names))
        proto = preds[1][-1] if isinstance(preds[1], tuple) else preds[1]
        results = []
        for i, (pred, original) in enumerate(zip(batches, orig_imgs, strict=True)):
            if self.args.retina_masks:
                ops.scale_boxes(img.shape[2:], pred[:, :4], original.shape)
            result = Results(original, self.batch[0][i], self.model.names, boxes=pred[:, :6])
            result.polygons = []
            for start in range(0, len(pred), 32):
                part = pred[start:start + 32]
                if self.args.retina_masks:
                    masks = ops.process_mask_native(proto[i], part[:, 6:], part[:, :4], original.shape[:2])
                else:
                    masks = ops.process_mask(proto[i], part[:, 6:], part[:, :4], img.shape[2:], upsample=True)
                chunk = Results(original, result.path, result.names, masks=masks)
                result.polygons.extend(nucleus_polygons(chunk))
            if not self.args.retina_masks:
                ops.scale_boxes(img.shape[2:], result.boxes.xyxy, original.shape)
            results.append(result)
        return results


def chunked_overlap_mask_iou(gt_map, predicted_masks, ntruth, chunk_size=32):
    """Match stock one-hot/bilinear mask IoU, expanding only a few GT nuclei at once."""
    if len(predicted_masks) == 0:
        return torch.empty((ntruth, 0), device=gt_map.device)
    predicted = predicted_masks.reshape(len(predicted_masks), -1).float()
    chunks = []
    for start in range(0, ntruth, chunk_size):
        ids = torch.arange(start + 1, min(start + chunk_size, ntruth) + 1,
                           device=gt_map.device).view(-1, 1, 1)
        binary = (gt_map == ids).float()
        if binary.shape[-2:] != predicted_masks.shape[-2:]:
            binary = F.interpolate(binary[None], predicted_masks.shape[-2:],
                                   mode='bilinear', align_corners=False)[0].gt_(.5)
        chunks.append(mask_iou(binary.reshape(len(binary), -1), predicted))
    if not chunks:
        return torch.empty((0, len(predicted_masks)), device=gt_map.device)
    return torch.cat(chunks)


class DenseSegmentationValidator(SegmentationValidator):
    def _process_batch(self, detections, gt_bboxes, gt_cls, pred_masks=None,
                       gt_masks=None, overlap=False, masks=False):
        if masks and overlap:
            iou = chunked_overlap_mask_iou(gt_masks, pred_masks, len(gt_cls))
            return self.match_predictions(detections[:, 5], gt_cls, iou)
        return super()._process_batch(detections, gt_bboxes, gt_cls,
                                      pred_masks, gt_masks, overlap, masks)


def chunk_mask_loss(coefficients, proto, boxes, area, encoded, ids):
    binary = (encoded == (ids + 1).reshape(-1, 1, 1)).float()
    return v8SegmentationLoss.single_mask_loss(binary, coefficients, proto, boxes, area)


class DenseSegmentationLoss(v8SegmentationLoss):
    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, target_bboxes,
                                    batch_idx, proto, pred_masks, imgsz, overlap):
        if not overlap:
            return super().calculate_segmentation_loss(fg_mask, masks, target_gt_idx, target_bboxes,
                                                        batch_idx, proto, pred_masks, imgsz, overlap)
        mask_h, mask_w = proto.shape[-2:]
        normalized = target_bboxes / imgsz[[1, 0, 1, 0]]
        areas = xyxy2xywh(normalized)[..., 2:].prod(2)
        boxes = normalized * proto.new_tensor([mask_w, mask_h, mask_w, mask_h])
        loss = proto.new_zeros(())
        for i in range(len(fg_mask)):
            selected = torch.where(fg_mask[i])[0]
            if not len(selected):
                loss = loss + (proto[i] * 0).sum() + (pred_masks[i] * 0).sum()
                continue
            for chunk in selected.split(32):
                values = (pred_masks[i, chunk], proto[i], boxes[i, chunk], areas[i, chunk],
                          masks[i], target_gt_idx[i, chunk])
                # Recompute a small chunk during backward instead of retaining all dense masks.
                if torch.is_grad_enabled():
                    loss = loss + checkpoint(chunk_mask_loss, *values, use_reentrant=False)
                else:
                    loss = loss + chunk_mask_loss(*values)
        return loss / fg_mask.sum()


class DenseSegmentationModel(SegmentationModel):
    def init_criterion(self):
        return DenseSegmentationLoss(self)


class DenseSegmentationTrainer(SegmentationTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DenseSegmentationModel(cfg, ch=3, nc=self.data['nc'], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = 'box_loss', 'seg_loss', 'cls_loss', 'dfl_loss'
        return DenseSegmentationValidator(self.test_loader, save_dir=self.save_dir,
                                           args=copy(self.args), _callbacks=self.callbacks)
