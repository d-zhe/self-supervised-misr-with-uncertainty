import torch 
import torch.nn as nn

import numpy as np 
import scipy

from torch.autograd import Variable


def base_detail_decomp(samples, gaussian_filter):
    #samplesLR: b, num_im, h, w
    b, num_im, h, w = samples.shape
    # fixed: first expand the input as b*num_im, 1, h, w, then apply the gaussian filter.
    # reshape back after applying the filter
    samples_reshaped = samples.view(b*num_im, 1, h, w)
    base   = gaussian_filter(samples_reshaped)

    base = base.view(b, num_im, h, w)
    detail = samples - base
    return base, detail #b, num_im, h, w



class GaussianLayer(nn.Module):
    def __init__(self, sigma=1):
        super(GaussianLayer, self).__init__()
        self.seq = nn.Sequential(
            nn.ReflectionPad2d(5), 
            nn.Conv2d(1, 1, 11, stride=1, padding=0, bias=None, groups=1)
        )

        self.sigma = sigma
        self.weights_init()
    def forward(self, x):
        return self.seq(x)

    def weights_init(self):
        n= np.zeros((11,11))
        n[5,5] = 1
        k = scipy.ndimage.gaussian_filter(n,sigma=self.sigma)
        for name, f in self.named_parameters():
            f.data.copy_(torch.from_numpy(k))
            f.requires_grad = False


class TVL1(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(TVL1,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[-2]
        w_x = x.size()[-1]
    
        count_h = self._tensor_size(x[...,1:,:])
        count_w = self._tensor_size(x[...,:,1:])        
    
        h_tv = torch.abs((x[...,1:,:]-x[...,:h_x-1,:])).sum()
        w_tv = torch.abs((x[...,:,1:]-x[...,:,:w_x-1])).sum()
        #print("h,w:", h_tv, w_tv)
        return self.TVLoss_weight*(h_tv/count_h+w_tv/count_w)/batch_size
        #return self.TVLoss_weight*(h_tv+w_tv)/batch_size
        
    def _tensor_size(self,t):
        return t.size()[-3]*t.size()[-2]*t.size()[-1]


class WarpedLoss(nn.Module):
    def __init__(self, device, p = 1, interpolation = 'bilinear'):
        super(WarpedLoss, self).__init__()
        if p == 1:
            self.criterion = nn.L1Loss(reduction='mean') #change to reduction = 'mean'
        if p == 2:
            self.criterion = nn.MSELoss(reduction='mean')
        self.interpolation = interpolation
        self.device = device


    def warp(self, x, flo):
        """
        warp an image/tensor (im2) back to im1, according to the optical flow
        x: [B, C, H, W] (im2)
        flo: [B, 2, H, W] flow
        """
        if torch.sum(flo*flo) == 0:
            return x
        else:
            
            B, C, H, W = x.size()

            # mesh grid
            xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
            yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
            xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
            yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
            grid = torch.cat((xx, yy), 1).float()
            grid = grid.to(self.device)
            
            vgrid = Variable(grid) + flo.to(self.device)

            if self.interpolation == 'bilinear':
                # scale grid to [-1,1] 
                vgrid[:,0,:,:] = 2.0*vgrid[:,0,:,:].clone() / max(W-1,1)-1.0
                vgrid[:,1,:,:] = 2.0*vgrid[:,1,:,:].clone() / max(H-1,1)-1.0

                vgrid = vgrid.permute(0,2,3,1)        
                output = nn.functional.grid_sample(x, vgrid,align_corners = True)

            if self.interpolation == 'bicubicTorch':
                # scale grid to [-1,1] 
                vgrid[:,0,:,:] = 2.0*vgrid[:,0,:,:].clone() / max(W-1,1)-1.0
                vgrid[:,1,:,:] = 2.0*vgrid[:,1,:,:].clone() / max(H-1,1)-1.0

                vgrid = vgrid.permute(0,2,3,1)        
                output = nn.functional.grid_sample(x, vgrid,align_corners = True,mode = 'bicubic', padding_mode="reflection")
                
                
            return output
        
    

    def forward(self, input, target, flow, losstype = 'L1', masks = None, Gaussian_Filter = None):
        # Warp input on target
        warped = self.warp(target, flow)
        border = 3
        input_ = input[...,border:-border,border:-border]
        warped_ = warped[...,border:-border,border:-border]
        if losstype == 'HighRes-net':
            warped_ = warped_/torch.sum(warped_, dim = (2,3), keepdims = True)*torch.sum(input_, dim = (2,3), keepdims = True)
        if losstype == 'Detail':
            _, warped_ =  base_detail_decomp(warped_, Gaussian_Filter)
            _, input_ =  base_detail_decomp(input_, Gaussian_Filter)
            
        if losstype == 'DetailReal':
            _, warped_ =  base_detail_decomp(warped_, Gaussian_Filter)
            _, input_ =  base_detail_decomp(input_, Gaussian_Filter)
            
            masks = masks[...,2:-2,2:-2]
            
            warped_ = warped_ * masks[:,:1] * masks[:,1:]
            input_ = input_ * masks[:,:1] * masks[:,1:]

        self.loss = self.criterion(input_, warped_)

        return self.loss