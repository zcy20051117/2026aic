from collections import Counter
import torch
import yaml

from bootstrap import HERE
from losses import FourSourceSAMLoss
from sampler import FourSourceSampler, SOURCES


def test_sampler():
    sources = [s for s, n in zip(SOURCES, (5037, 1795, 1024, 1669)) for _ in range(n)]
    for epoch in range(1, 11):
        sampler = FourSourceSampler(sources, seed=42+epoch)
        assert sampler.steps == 1215 and len(sampler) == 9720
        assert set(sampler) == set(range(9525))
        assert sampler.source_counts == dict(zip(SOURCES, (5041, 1795, 1215, 1669)))
        assert all(len(w) == len(set(w)) == 8 and {sources[i] for i in w} == set(SOURCES) for w in sampler.windows)
        sampler9 = FourSourceSampler(sources, seed=42+epoch, window_size=9)
        assert sampler9.steps == 1063 and len(sampler9) == 9567
        assert set(sampler9) == set(range(9525))
        assert sampler9.source_counts == dict(zip(SOURCES, (5040, 1795, 1063, 1669)))
        assert all(len(w) == len(set(w)) == 9 and {sources[i] for i in w} == set(SOURCES) for w in sampler9.windows)


def test_actual_loss_weighting_and_accumulation(batch_size=2, accumulation=4):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    config = yaml.safe_load((HERE/'config.yaml').read_text())
    criterion = FourSourceSAMLoss(config, .5449948559670782)
    count = batch_size * accumulation
    sources = ['train_car','loveda','train_no_car','trainadd','train_car','train_no_car','train_no_car','loveda','train_no_car'][:count]
    outputs = (torch.randn(count,8,12,12,requires_grad=True), torch.randn(count,7,8,8,requires_grad=True),
               torch.randn(count,7,requires_grad=True))
    labels = torch.randint(0,9,(count,24,24))
    # A LoveDA sample has no vehicle pixels, but all eight classes remain supervised.
    labels[1].clamp_(max=7)
    ref = sum(criterion.base(*(x[i:i+1] for x in outputs), labels[i:i+1])['loss']
              * config['data']['source_weights'][s] for i,s in enumerate(sources))/count/criterion.normalizer
    expected = torch.autograd.grad(ref, outputs, retain_graph=True)
    full = criterion(outputs, labels, sources)['loss']
    torch.testing.assert_close(full, ref)
    for start in range(0,count,batch_size):
        result = criterion(tuple(x[start:start+batch_size] for x in outputs), labels[start:start+batch_size], sources[start:start+batch_size])
        (result['loss']/accumulation).backward()
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual.grad, reference, rtol=1e-5, atol=1e-7)
    assert outputs[0].grad[1,7].abs().sum() > 0
    ignored = criterion(tuple(x[:1] for x in outputs), torch.zeros_like(labels[:1]), ['loveda'])
    assert ignored['loss'].item() == 0


if __name__ == '__main__':
    test_sampler()
    test_actual_loss_weighting_and_accumulation()
    test_actual_loss_weighting_and_accumulation(3,3)
    print('PASS: ten-epoch coverage, four-source windows, actual SAM loss weighting, 2x4 and 3x3 gradients, full eight-class supervision, ignore labels.')
