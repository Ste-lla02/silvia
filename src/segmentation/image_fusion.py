from typing import List
import numpy as np


def bbox_from_mask(mask: np.ndarray):
    y_indices, x_indices = np.where(mask)

    if len(x_indices) == 0 or len(y_indices) == 0:
        return [0, 0, 0, 0]

    x_min = int(np.min(x_indices))
    x_max = int(np.max(x_indices))
    y_min = int(np.min(y_indices))
    y_max = int(np.max(y_indices))

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    return [x_min, y_min, width, height]


def boxes_overlap(box1, box2) -> bool:
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    return x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1


class Fusion:
    """Fusion of the masks found on different channels of the same image.

    Two masks of different channels describe the same region when their
    intersection over union (IoU) is greater than ``th1``. They are then merged
    into their union when the IoU is at least ``th2`` (the masks agree), into
    their intersection otherwise (only the common part is trusted).

    The channels are combined with one of two policies:
      * ``all``: a region is kept only if it is found on every channel;
      * ``any``: a region is kept if it is found on at least one channel;
        regions found on more channels appear once.

    The slave channels are combined first, with ``inter_slave_operator``; the
    result is then combined with the master channels, with ``inter_master_operator``.
    """

    def __init__(self, conf):
        self.masters = conf.get('masters')
        self.slaves = conf.get('slaves')
        self.is_k = conf.get('inter_slave_operator')
        self.im_k = conf.get('inter_master_operator')
        self.fusion_channel = conf.get('fusion_channel')
        self.th1 = conf.get('th1')
        self.th2 = conf.get('th2')

    def get_masters(self):
        return self.masters

    def get_slaves(self):
        return self.slaves

    def get_channels(self):
        retval = list(self.masters)
        retval.extend(x for x in self.slaves if x not in retval)
        return retval

    def get_fusion_channel(self):
        return self.fusion_channel

    @staticmethod
    def iou(mask1, mask2) -> float:
        if not boxes_overlap(mask1['bbox'], mask2['bbox']):
            return 0.0
        seg1 = mask1['segmentation']
        seg2 = mask2['segmentation']
        union_sum = np.logical_or(seg1, seg2).sum()
        if union_sum == 0:
            return 0.0
        return float(np.logical_and(seg1, seg2).sum() / union_sum)

    def merge(self, mask1, mask2, iou):
        """Merges two masks of the same region: union if they agree, intersection otherwise."""
        operator = np.logical_or if iou >= self.th2 else np.logical_and
        seg = operator(mask1['segmentation'], mask2['segmentation'])
        merged = dict()
        merged['segmentation'] = seg
        merged['bbox'] = bbox_from_mask(seg)
        merged['area'] = int(np.sum(seg))
        merged['crop_box'] = mask1.get('crop_box')
        for key in ('predicted_iou', 'stability_score'):
            values = [m[key] for m in (mask1, mask2) if m.get(key) is not None]
            if values:
                merged[key] = min(values)
        merged['sources'] = sorted(set(mask1.get('sources', [])) | set(mask2.get('sources', [])))
        return merged

    def best_match(self, mask, candidates):
        """Index and IoU of the candidate that best overlaps the mask; (None, 0) if none exceeds th1."""
        best_index, best_iou = None, 0.0
        for index, candidate in enumerate(candidates):
            value = self.iou(mask, candidate)
            if value > self.th1 and value > best_iou:
                best_index, best_iou = index, value
        return best_index, best_iou

    def __fusion_all(self, channels_to_merge):
        names = list(channels_to_merge.keys())
        result = list(channels_to_merge[names[0]])
        for name in names[1:]:
            others = channels_to_merge[name]
            kept = list()
            for mask in result:
                index, value = self.best_match(mask, others)
                if index is not None:
                    merged = self.merge(mask, others[index], value)
                    if merged['area'] > 0:
                        kept.append(merged)
            result = kept
        return result

    def __fusion_any(self, channels_to_merge):
        names = list(channels_to_merge.keys())
        result = list(channels_to_merge[names[0]])
        for name in names[1:]:
            for mask in channels_to_merge[name]:
                index, value = self.best_match(mask, result)
                if index is None:
                    result.append(mask)
                else:
                    merged = self.merge(result[index], mask, value)
                    if merged['area'] > 0:
                        result[index] = merged
        return result

    def __fusion_policy(self, channels_to_merge, k):
        if not channels_to_merge:
            return []
        if k == 'any':
            return self.__fusion_any(channels_to_merge)
        if k == 'all':
            return self.__fusion_all(channels_to_merge)
        raise ValueError(f"Unknown fusion policy: {k}")

    @staticmethod
    def _tag(masks, channel):
        """Copies of the masks that remember the channel they come from."""
        return [{**mask, 'sources': [channel]} for mask in masks]

    def mask_voting(self, mask_list: dict, channels: List[str]) -> List[dict]:
        """Returns the fused masks, as new dictionaries with identifiers 0..n-1."""
        slaves = {key: self._tag(mask_list[key], key) for key in channels if key in self.slaves}
        to_merge = {key: self._tag(mask_list[key], key) for key in channels if key in self.masters}
        if slaves:
            for key, masks in slaves.items():
                print(f"{key} (slave) has {len(masks)} masks")
            to_merge['slaves_merged'] = self.__fusion_policy(slaves, self.is_k)
        for key, masks in to_merge.items():
            print(f"{key} has {len(masks)} masks")
        final = self.__fusion_policy(to_merge, self.im_k)
        retval = list()
        for identifier, mask in enumerate(final):
            mask = dict(mask)
            mask['id'] = identifier
            mask.pop('merged', None)
            retval.append(mask)
        return retval
