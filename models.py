import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 


class ResBlock(nn.Module):
    def __init__(self, conv_dim):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=conv_dim, out_channels=conv_dim,
                               kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.conv2 = nn.Conv2d(in_channels=conv_dim, out_channels=conv_dim,
                               kernel_size=3, stride=1, padding=1, padding_mode='reflect')

    def forward(self, input):
        out = self.conv1(input)
        out = F.relu(out)
        out = self.conv2(out)
        out = input + out
        return out
    

########################## Decoder ############################
class DecoderNet(nn.Module):
    def __init__(self, in_dim=64, out_dim=1, num_blocks=10):
        super(DecoderNet, self).__init__()
        self.inputConv = nn.Conv2d(in_channels=in_dim, out_channels=64, kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.ResBlocks = nn.Sequential(*[ResBlock(64) for i in range(num_blocks)])
        self.outputConv = nn.Conv2d(in_channels=64, out_channels=out_dim, kernel_size=3, stride=1, padding=1, padding_mode='reflect')

    def forward(self, input):
        out = self.inputConv(input)
        out = self.ResBlocks(out)
        #out = self.deconv1(out)
        #out = F.relu(out)
        #out = self.deconv2(out)
        out = F.relu(out)
        out = self.outputConv(out)
        return out


######################### Encoder ##############################
class EncoderNet(nn.Module):
    def __init__(self, in_dim=1, conv_dim = 32, out_dim=32, num_blocks=4):
        super(EncoderNet, self).__init__()
        self.inputConv = nn.Conv2d(in_channels=in_dim, out_channels=conv_dim, kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.ResBlocks = nn.Sequential(*[ResBlock(conv_dim) for i in range(num_blocks)])

        self.outputConv = nn.Conv2d(in_channels=conv_dim, out_channels=out_dim, kernel_size=3, stride=1, padding=1, padding_mode='reflect')

    def forward(self, input):
        out = self.inputConv(input)
        out = self.ResBlocks(out)
        out = F.relu(out)
        out = self.outputConv(out)
        return out
    


    
    
###########################################################################
class ConvLeaky(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(ConvLeaky, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_dim, out_channels=out_dim,
                               kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.conv2 = nn.Conv2d(in_channels=out_dim, out_channels=out_dim,
                               kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        #nn.init.kaiming_normal_(self.conv1.weight)
        #nn.init.kaiming_normal_(self.conv2.weight)
        
        
    def forward(self, input):
        out = self.conv1(input)
        #print('conv1: {}'.format(out.size()))
        out = F.leaky_relu(out, 0.2)
        out = self.conv2(out)
        out = F.leaky_relu(out, 0.2)
        return out
    
class FNetBlock(nn.Module):
    def __init__(self, in_dim, out_dim, mode):
        super(FNetBlock, self).__init__()
        self.convleaky = ConvLeaky(in_dim, out_dim)
        if mode == "maxpool":
            self.final = lambda x: F.max_pool2d(x, kernel_size=2)
        elif mode == "bilinear":
            self.final = lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        else:
            raise Exception('mode must be maxpool or bilinear')

    def forward(self, input):
        out = self.convleaky(input)
        out = self.final(out)
        return out

class FNet(nn.Module):
    def __init__(self, in_dim=2, range_ = 5., out_channels = 2):
        super(FNet, self).__init__()
        self.convPool1 = FNetBlock(in_dim, 32, mode="maxpool")
        self.convPool2 = FNetBlock(32, 64, mode="maxpool")
        self.convPool3 = FNetBlock(64, 128, mode="maxpool")
        self.convBinl1 = FNetBlock(128, 256, mode="bilinear")
        self.convBinl2 = FNetBlock(256, 128, mode="bilinear")
        self.convBinl3 = FNetBlock(128, 64, mode="bilinear")
        self.seq = nn.Sequential(self.convPool1, self.convPool2, self.convPool3,
                                 self.convBinl1, self.convBinl2, self.convBinl3)
        self.conv1 = nn.Conv2d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=out_channels, kernel_size=3, stride=1, padding=1, padding_mode='reflect')
        self.range = range_
        #nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
    def forward(self, input):
        out = self.seq(input)
        out = self.conv1(out)
        out = F.leaky_relu(out, 0.2)
        out = self.conv2(out)
        self.out = torch.tanh(out)*self.range
        #self.out.retain_grad()
        return self.out