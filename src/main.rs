use rand::prelude::*;
use std::env;
const K: usize = 4;

/// Contains all needed information about an image file.
struct ImageProcessing {
    photograph: image::RgbImage,
    centroids: [[u8; 3]; K],
    centroid_labels: Vec<u8>,
    inertia: f64,
    num_samps: usize,
}

impl ImageProcessing {

    /// Calculates and returns the distance between the point and all centroids.
    ///
    /// # Arguments
    /// * `pt` - The pixel, as &image::Rgb<u8>, whose distance from centroids is calculated. 
    /// # Returns:
    /// The distance from each centroid to pt stored in [f64; K].
    fn dist_pt_centroids(&self, pt: &image::Rgb<u8>) -> [f64; K] {
        let mut sum: [f64; K] = [0.; K];
        for i in 0..K {
            for j in 0..3 {
                sum[i] += (pt[j] as f64) - (self.centroids[i][j] as f64);
            }
            sum[i] = sum[i].powf(2.).powf(0.5);
        }
        sum
    }

    /// Gives each centroid a random 8bit rgb value.
    fn initialize_centroids(&mut self) {
        let mut rng = rand::rng();
        let nums: Vec<u8> = (0..255).collect();
        for i in 0..K {
            for j in 0..3 {
                self.centroids[i][j] = nums.choose(&mut rng).cloned().expect("Failed to get value");
            }
        }
    }

    /// Updates self.centroid_labels so that each self.centroid_labels[i] is the index of the centroid for which the ith pixel is closest to.
    fn update_labels(&mut self) {
        let mut dists: Vec<[f64; K]> = vec![[0.; K]; self.num_samps];
        for i in 0..self.num_samps {
            let x: u32 = (i as u32) / self.photograph.height();
            let y: u32 = (i as u32) % self.photograph.height();
            dists[i] = self.dist_pt_centroids(self.photograph.get_pixel(x, y));
            let mut min: f64 = 100000.;
            let mut id: u8 = 0;
            for j in 0..K {
                if dists[i][j] < min {
                    min = dists[i][j];
                    id = j as u8;
                }
            }
            self.centroid_labels[i] = id;
        }
    }

    /// Recalculates the rgb values of the centroids. If a centroid has no pixel assigned to it, it is given another random 8bit rgb value.
    /// Otherwise, it is given the average rgb value of pixels assigned to it.
    fn update_centroids(&mut self) {
        for i in 0..K {
            let mut num_k: usize = 0;
            let mut sums: [usize; 3] = [0; 3];
            for j in 0..self.num_samps {
                if i as u8 == self.centroid_labels[j] {
                    num_k += 1;
                    let x: u32 = (j as u32) / self.photograph.height();
                    let y: u32 = (j as u32) % self.photograph.height();
                    for k in 0..3 {
                        sums[k] += self.photograph.get_pixel(x, y)[k] as usize;
                    }
                }
            }
            if num_k == 0 {
                let mut rng = rand::rng();
                let nums: Vec<u8> = (0..255).collect();
                for j in 0..3 {
                    self.centroids[i][j] = nums.choose(&mut rng).cloned().expect("Failed to get value.");
                }
                continue;
            }
            for j in 0..3 {
                self.centroids[i][j] = (sums[j] / num_k as usize) as u8;
            }
        }
    }

    /// Calculates the inertia of the clustering using the current centroids and centroid labels.
    fn compute_inertia(&mut self) {
        let mut inertia: f64 = 0.;
        for i in 0..K {
            let mut sum: f64 = 0.;
            for j in 0..self.num_samps {
                if i as u8 != self.centroid_labels[j] {
                    continue;
                }
                let x: u32 = (i as u32) / self.photograph.height();
                let y: u32 = (i as u32) / self.photograph.height();
                let mut subs: [f64; 3] = [0.; 3];
                for k in 0..3 {
                    subs[k] = (self.photograph.get_pixel(x, y)[k] as f64 - self.centroids[i][k] as f64).powf(2.);
                    sum += subs[k];
                }
            }
            inertia += sum;
        }
        self.inertia = inertia / self.num_samps as f64;
    }

    /// Runs one iteration of a kmeans clustering on the image's pixels.
    ///
    /// # Arguments
    /// * `tol` - If the absolute value of the difference between last inertia and current inertia is less than this value, terminate process.
    /// * `max_iter` - Always terminate algorithm after this many iterations.
    fn cluster(&mut self, tol: f64, max_iter: usize) {
        self.initialize_centroids();
        for _i in 0..max_iter {
            self.update_labels();
            self.update_centroids();
            let old_inertia = self.inertia;
            self.compute_inertia();
            if self.inertia - old_inertia < tol && self.inertia - old_inertia > -tol {
                break;
            }
        }
    }

    /// Runs the specified number of kmeans clusterings on the image and sets values to the one with the lowest inertia.
    ///
    /// # Arguments
    /// * `n_iter` - The number of kmeans clusterings to perform.
    fn cluster_batch(&mut self, n_iter: usize) {
        let mut best_centroids: [[u8; 3]; K] = [[0; 3]; K];
        let mut best_labels: Vec<u8> = vec![0; self.num_samps];
        let mut best_inertia: f64 = 1000000.;
        for _i in 0..n_iter {
            self.cluster(0.01, 1000);
            if self.inertia < best_inertia {
                best_centroids = self.centroids;
                best_labels = self.centroid_labels.clone();
                best_inertia = self.inertia;
            }
        }
        self.inertia = best_inertia;
        self.centroids = best_centroids;
        self.centroid_labels = best_labels.clone();
    }

    /// Replaces the rgb value of each pixel in the image with that of its assigned centroid.
    fn replace_color_with_centroid(&mut self) {
        for i in 0..self.num_samps {
            for j in 0..K {
                if j as u8 == self.centroid_labels[i] {
                    let x: u32 = (i as u32) / self.photograph.height();
                    let y: u32 = (i as u32) % self.photograph.height();
                    let pixel: image::Rgb<u8> = image::Rgb::<u8>::from(self.centroids[j]);
                    self.photograph.put_pixel(x, y, pixel);
                }
            }
        }
    }

    /// Writes out the image::RgbImage value to a new image file.
    fn create_image_file(&self, name: &String) {
       let _ = self.photograph.save(name);
    }
}

/// Creates an ImageProcessing object using the passed file locations,
///
/// # Arguments
/// * `file_name` - The location of the image to be used for kmeans clustering as a String.
/// # Returns:
/// The created ImageProcessing object.
fn build_proc(file_name: &String) -> ImageProcessing {
    let photo = image::open(&file_name).expect("File not found.");
    ImageProcessing {
        centroid_labels: vec![0; (photo.height() * photo.width()) as usize],
        inertia: -1.,
        num_samps: (photo.height() * photo.width()) as usize,
        photograph: photo.as_rgb8().cloned().expect("Failed to get rgb image."),
        centroids: [[0; 3]; K],
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut photo = build_proc(&args[1]);
    photo.cluster_batch(10);
    photo.replace_color_with_centroid();
    photo.create_image_file(&args[2]);
}