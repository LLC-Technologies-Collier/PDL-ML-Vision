package PDL::ML::Vision;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use PDL::ML;
use PDL::ML::Vision::Transforms;

our $VERSION = '0.002';

my %BACKENDS = (
    pdl    => 'PDL::ML::Vision::Transforms',
    opencv => 'PDL::Transform::OpenCV',
);

sub _try_require {
    my ($pkg) = @_;
    (my $file = "$pkg.pm") =~ s{::}{/}g;
    return 1 if $INC{$file};
    return eval "require $pkg; 1";
}

sub register_backend {
    my ($class, $name, $pkg) = @_;
    croak 'backend name and package required'
        unless defined $name && length $name && defined $pkg && length $pkg;
    $BACKENDS{$name} = $pkg;
    return 1;
}

sub backends {
    my ($class) = @_;
    my @found;
    for my $name (sort keys %BACKENDS) {
        push @found, $name if _try_require($BACKENDS{$name});
    }
    return @found;
}

sub backend {
    my ($class, $name) = @_;
    if (defined $name && length $name) {
        my $pkg = $BACKENDS{$name} // croak "Unknown vision backend '$name'";
        _try_require($pkg) or croak "Vision backend '$name' ($pkg) is not installed";
        return $pkg;
    }
    return $BACKENDS{opencv} if _try_require($BACKENDS{opencv});
    return $BACKENDS{pdl};
}

sub load_model {
    my ($class, $target, %opts) = @_;
    croak 'model path or URI is required' unless defined $target && length $target;
    return PDL::ML->load($target, %opts);
}

sub transforms {
    return 'PDL::ML::Vision::Transforms';
}

sub imread {
    my ($class, $path) = @_;
    if (!defined $path && defined $class && -f $class) {
        $path = $class;
    }
    croak 'imread requires an existing file path'
        unless defined $path && length $path && -f $path;

    # 1. Pure-Perl PNM (P6 RGB / P5 grayscale) fast path
    if ($path =~ /\.(?:ppm|pgm|pnm)\z/i) {
        return _read_pnm($path);
    }

    # 2. OpenCV Imgcodecs if installed
    if (_try_require('PDL::OpenCV::Imgcodecs')) {
        return PDL::OpenCV::Imgcodecs::imread($path, PDL::OpenCV::Imgcodecs::IMREAD_COLOR());
    }

    # 3. Core PDL::IO::Pic (rpic)
    if (_try_require('PDL::IO::Pic')) {
        my $img = PDL::IO::Pic::rpic($path);
        return $img;
    }

    croak "Cannot decode '$path': install PDL::OpenCV or netpbm (for PDL::IO::Pic), or use PPM/PGM";
}

sub imwrite {
    my ($class, $path, $img) = @_;
    if (ref($path) && eval { $path->isa('PDL') }) {
        $img  = $path;
        $path = $class;
    }
    croak 'imwrite requires a file path and PDL ndarray'
        unless defined $path && length $path && ref($img) && eval { $img->isa('PDL') };

    if ($path =~ /\.(?:ppm|pgm|pnm)\z/i) {
        return _write_pnm($path, $img);
    }
    if (_try_require('PDL::OpenCV::Imgcodecs')) {
        return PDL::OpenCV::Imgcodecs::imwrite($path, $img);
    }
    if (_try_require('PDL::IO::Pic')) {
        PDL::IO::Pic::wpic($img, $path);
        return 1;
    }
    croak "Cannot encode '$path': install PDL::OpenCV or netpbm (for PDL::IO::Pic), or use PPM/PGM";
}

sub _read_pnm {
    my ($path) = @_;
    open my $fh, '<:raw', $path or croak "Cannot open '$path': $!";
    local $/;
    my $raw = <$fh>;
    close $fh;

    my ($magic, $w, $h, $maxval, $rest) =
        $raw =~ /\A(P[56])\s+(?:#[^\n]*\n\s*)*(\d+)\s+(?:#[^\n]*\n\s*)*(\d+)\s+(?:#[^\n]*\n\s*)*(\d+)\s(.*)\z/s;
    croak "Invalid PNM header in '$path'" unless defined $magic && $maxval == 255;

    my $c = ($magic eq 'P6') ? 3 : 1;
    my $expected = $c * $w * $h;
    croak "Truncated PNM payload in '$path'" unless length($rest) >= $expected;
    my $p = PDL->zeroes(PDL::byte(), $c, $w, $h);
    ${ $p->get_dataref } = substr($rest, 0, $expected);
    $p->upd_data;
    return ($c == 1) ? $p->slice('(0),:,:')->sever : $p;
}

sub _write_pnm {
    my ($path, $img) = @_;
    my $b = $img->byte->sever;
    my ($magic, $w, $h);
    if ($b->ndims == 3 && $b->dim(0) == 3) {
        ($magic, $w, $h) = ('P6', $b->dim(1), $b->dim(2));
    } elsif ($b->ndims == 2) {
        ($magic, $w, $h) = ('P5', $b->dim(0), $b->dim(1));
    } else {
        croak 'PNM imwrite requires a 2D (W, H) or 3D (3, W, H) ndarray';
    }
    open my $fh, '>:raw', $path or croak "Cannot write '$path': $!";
    print {$fh} "$magic\n$w $h\n255\n", ${ $b->get_dataref };
    close $fh;
    return 1;
}

1;

__END__

=head1 NAME

PDL::ML::Vision - Vision transforms, pluggable CV backends (OpenCV/PDL), and model loading for PDL::ML

=head1 DESCRIPTION

Provides TorchVision-style ndarray transforms in L<PDL::ML::Vision::Transforms>,
model loading via L<PDL::ML>, and a pluggable backend registry designed so
optional native computer-vision backends such as C<PDL::ML::Vision::OpenCV>
(image/video I/O, color-space conversion, bicubic/affine warps, classical CV)
slot cleanly into the C<PDL::ML::Vision::*> namespace.

=head1 SYNOPSIS

  use strict;
  use warnings;
  use PDL;
  use PDL::ML::Vision;
  use PDL::ML::Vision::Transforms qw(compose resize normalize);

  my $img_cwh = sequence(byte, 3, 256, 256);
  my $pipe = compose(
      sub { resize($_[0], 224, 224) },
      sub { normalize($_[0], mean => [0.485, 0.456, 0.406], std => [0.229, 0.224, 0.225]) },
  );
  my $out = $pipe->($img_cwh);

=head1 METHODS

=head2 backends

  my @available = PDL::ML::Vision->backends;

Returns the sorted list of installed backend names (for example C<'pdl'>, and
C<'opencv'> when L<PDL::ML::Vision::OpenCV> from L<PDL::OpenCV> is installed).

=head2 backend

  my $pkg = PDL::ML::Vision->backend;           # prefers 'opencv', falls back to 'pdl'
  my $pdl = PDL::ML::Vision->backend('pdl');    # explicit pure-PDL backend

Returns the package name of the requested vision backend, or auto-selects
C<opencv> if installed and falls back to C<pdl>. Croaks if an explicitly named
backend is unknown or not installed.

=head2 register_backend

  PDL::ML::Vision->register_backend(custom => 'My::Vision::Backend');

Registers an additional vision backend package under C<$name>.

=head2 load_model

  my $model = PDL::ML::Vision->load_model('resnet50.onnx', device => 'cuda');

Loads a vision model via L<PDL::ML/load>, forwarding any options.

=head2 transforms

  my $t_pkg = PDL::ML::Vision->transforms;  # 'PDL::ML::Vision::Transforms'

Returns the default transforms package name.

=head1 STATUS

This module is experimental; its API may change as it aligns with L<PDL::Transform> and L<PDL::OpenCV>.

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
